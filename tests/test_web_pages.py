"""每个页面和只读接口都能打开；数据库换成 PostgreSQL 时同样如此。"""
import base64
import json
import re

import pytest
import yaml
from fastapi.testclient import TestClient

from vat.config import build_starter_config
from vat.database import Database
from vat.models import Playlist, SourceType, TaskStatus, TaskStep, Video

# 需要访问外部网站，或者不会结束的接口
_SKIP = re.compile(r"^/api/bilibili/|^/bilibili|/stream$|^/docs|^/redoc|^/openapi|^/static|^/api/test-center/.*(models|probe)")


@pytest.fixture
def site(tmp_path, monkeypatch):
    from vat.web import app as web, deps
    from vat.web.routes import tasks
    data = build_starter_config()
    data["storage"].update(output_dir=str(tmp_path / "videos"), database_path=str(tmp_path / "db.sqlite"),
                           work_dir=str(tmp_path / "work"), cache_dir=str(tmp_path / "cache"))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(tasks, "_job_manager", None, raising=False)
    deps.set_web_config_path(str(path))
    db = Database(data["storage"]["database_path"], output_base_dir=data["storage"]["output_dir"])
    for number, duration in enumerate(("", 12.5, None)):
        db.add_video(Video(id=f"v{number}", source_type=SourceType.YOUTUBE, source_url=f"https://youtu.be/v{number}",
                           title=f"标题{number}", metadata={"duration": duration, "upload_date": "20260101"}))
        for step in list(TaskStep)[: number * 3]:
            db.update_task_status(f"v{number}", step, TaskStatus.COMPLETED)
    db.add_playlist(Playlist(id="p1", title="列表", source_url="https://youtube.com/playlist?list=p1"))
    for number in range(3):
        db.add_video_to_playlist(f"v{number}", "p1", number)
    folder = tmp_path / "videos" / "v1"
    folder.mkdir(parents=True)
    (tmp_path / "videos" / "_uploads").mkdir()
    (tmp_path / "videos" / "_uploads" / "a.mp4").write_bytes(b"video")
    (folder / "original.mp4").symlink_to("../_uploads/a.mp4")
    yield TestClient(web.app, raise_server_exceptions=False)
    deps.set_web_config_path(None)
    monkeypatch.setattr(tasks, "_job_manager", None, raising=False)


def test_every_page_opens(site):
    values = {"video_id": "v1", "playlist_id": "p1", "table_name": "videos", "filename": "original.mp4"}
    opened, broken = 0, []
    for route in site.app.routes:
        path = getattr(route, "path", "")
        if "GET" not in (getattr(route, "methods", None) or ()) or _SKIP.search(path):
            continue
        url = re.sub(r"{(\w+)(:path)?}", lambda match: values.get(match.group(1), "none"), path)
        for query in ("", "?sort_by=duration&page=1") if path in ("/", "/playlists/{playlist_id}") else ("",):
            response = site.get(url + query, follow_redirects=False)
            opened += 1
            if response.status_code >= 500:
                broken.append((url + query, response.text[-300:]))
    assert not broken
    assert opened > 30


def test_uploaded_original_can_be_viewed_but_nothing_outside(site):
    assert site.get("/api/files/view/v1/original.mp4").content == b"video"
    assert site.get("/api/files/view/v1/..%2F..%2Fconfig.yaml").status_code == 403


# ---- 配置编辑页不把密钥发给浏览器 ----

_KEYS = ("sk-abcdef1234567890xy", "sk-zzz999888777666xy", "p@ss: #1", "proxypass77")
_CONFIG_WITH_KEYS = """
llm:
  api_key: sk-abcdef1234567890xy  # 主密钥
  base_url: https://relay.example/v1
downloader:
  youtube: YOUTUBE
  video_info_translate: {api_key: "sk-zzz999888777666xy", model: m2}
  scene_identify:
    api_key: ${SCENE_KEY}
proxy:
  http_proxy: "http://me:proxypass77@10.0.0.1:8080"
web:
  access_password: 'p@ss: #1'
"""


@pytest.fixture
def editor(site, tmp_path, monkeypatch):
    """打开配置编辑页的浏览器，和它正在编辑的文件。"""
    from vat.web import deps
    from vat.web.app import app
    monkeypatch.setenv("SCENE_KEY", "from-environment")
    path = tmp_path / "config.yaml"
    others = yaml.safe_load(path.read_text(encoding="utf-8"))
    youtube = json.dumps(others["downloader"]["youtube"])
    for name in ("llm", "downloader", "proxy", "web"):
        others.pop(name, None)
    path.write_text(_CONFIG_WITH_KEYS.replace("YOUTUBE", youtube)
                    + yaml.safe_dump(others, allow_unicode=True, sort_keys=False), encoding="utf-8")
    deps.set_web_config_path(str(path))
    password = base64.b64encode(b":p@ss: #1").decode()
    return TestClient(app, headers={"Authorization": f"Basic {password}"}), path


def test_config_page_never_receives_keys(editor):
    client, path = editor
    response = client.get("/api/test-center/config/main")
    assert response.status_code == 200
    for key in _KEYS:
        assert key not in response.text
    state = response.json()
    assert "# 主密钥" in state["yaml_text"] and "${SCENE_KEY}" in state["yaml_text"]
    assert state["structured_data"]["llm"]["api_key"].startswith("sk-***")
    assert "10.0.0.1:8080" in state["structured_data"]["proxy"]["http_proxy"]


def test_unchanged_keys_survive_editing(editor):
    client, path = editor
    before = path.read_text(encoding="utf-8")
    text = client.get("/api/test-center/config/main").json()["yaml_text"]
    assert client.post("/api/test-center/config/main", json={"content": text}).status_code == 200
    assert path.read_text(encoding="utf-8") == before  # 什么都没改，文件一个字也不变

    changed = text.replace("model: m2", "model: m3")
    assert client.post("/api/test-center/config/main", json={"content": changed}).status_code == 200
    assert path.read_text(encoding="utf-8") == before.replace("model: m2", "model: m3")

    shown = client.get("/api/test-center/config/main").json()["structured_data"]
    saved = client.post("/api/test-center/config/main/form", json={"updates": {
        "llm.api_key": shown["llm"]["api_key"], "llm.model": "m9",
        "downloader.video_info_translate.api_key": "sk-new-key-0123456789"}})
    assert saved.status_code == 200 and "sk-new-key" not in saved.text
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["llm"]["api_key"] == _KEYS[0] and data["llm"]["model"] == "m9"
    assert data["downloader"]["video_info_translate"]["api_key"] == "sk-new-key-0123456789"


@pytest.mark.parametrize("written", ["'ab''cd-0123456789'", '"ab\\tcd: \\"x\\" # 1"', "sk-0123456789''abcdef"])
def test_keys_with_quotes_can_be_edited(editor, written):
    client, path = editor
    before = path.read_text(encoding="utf-8").replace("api_key: sk-abcdef1234567890xy ", f"api_key: {written} ")
    path.write_text(before, encoding="utf-8")
    key = yaml.safe_load(before)["llm"]["api_key"]
    state = client.get("/api/test-center/config/main")
    assert state.status_code == 200 and key not in state.json()["yaml_text"]
    changed = state.json()["yaml_text"].replace("model: m2", "model: m3")
    assert client.post("/api/test-center/config/main", json={"content": changed}).status_code == 200
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["llm"]["api_key"] == key and data["downloader"]["video_info_translate"] == {"api_key": _KEYS[1], "model": "m3"}


def test_hidden_key_in_the_wrong_place_is_refused(editor):
    client, path = editor
    before = path.read_bytes()
    text = client.get("/api/test-center/config/main").json()["yaml_text"]
    response = client.post("/api/test-center/config/main", json={"content": text.replace("sk-***xy", "sk-***zz", 1)})
    assert response.status_code == 400 and "***" in response.json()["detail"]
    assert path.read_bytes() == before


def test_restoring_a_backup_keeps_its_keys(editor):
    client, path = editor
    before = path.read_text(encoding="utf-8")
    client.post("/api/test-center/config/main/form", json={"updates": {"llm.api_key": "sk-another-0123456789"}})
    backup = client.get("/api/test-center/config/main").json()["backups"][0]["name"]
    assert client.post("/api/test-center/config/main/restore", json={"backup_name": backup}).status_code == 200
    assert path.read_text(encoding="utf-8") == before


def test_long_file_names_can_be_uploaded(site):
    from vat.web.app import _short_name
    assert _short_name("短名.mp4") == "短名.mp4"
    name = _short_name("很长的标题" * 40 + ".mp4")
    assert name.endswith(".mp4") and len(name.encode()) <= 160 and "\ufffd" not in name


def test_leftovers_of_crashed_tasks_are_removed_by_every_server(site, monkeypatch):
    """不只家用版：普通服务器也要定期清理本机工作目录。"""
    import threading
    from types import SimpleNamespace
    from vat.web import app as web
    done, stopping = [], threading.Event()
    monkeypatch.setattr(stopping, "wait", lambda _seconds: bool(done))

    def fail():
        raise OSError("存储没有连接")

    monkeypatch.setattr(web, "get_db", lambda: SimpleNamespace(
        backup_daily=fail, storage=SimpleNamespace(remove_stale_work_files=lambda: done.append(1))))
    web._daily_upkeep(stopping)
    assert done
