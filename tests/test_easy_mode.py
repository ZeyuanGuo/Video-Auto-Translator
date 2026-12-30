"""家用版的设置、翻译服务说明和失败说明：不需要浏览器和模型。"""

import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from vat.config import Config
from vat.services import quick_translate, translation_service
from vat.services.home_config import build_home_config, config_path, ensure_home_config, update_settings
from vat.services.translation_service import clean_key, explain, provider_by_key


def test_settings_survive_damage_and_keep_the_key(tmp_path):
    path = config_path(tmp_path)
    assert ensure_home_config(tmp_path) == "created"
    assert ensure_home_config(tmp_path) == "ok"
    update_settings(path, {"llm.api_key": "k-1", "llm.base_url": "https://a/v1"})
    for damage in (b"", b"storage: [", path.read_bytes()[:500], b"\xff\xfe\x00"):
        path.write_bytes(damage)
        assert ensure_home_config(tmp_path) == "restored"
        assert Config.from_yaml(str(path)).llm.api_key == "k-1"
    path.unlink()
    path.with_name("config.yaml.bak").unlink()
    (tmp_path / "prepared.json").write_text("{}")
    assert ensure_home_config(tmp_path) == "created"
    assert not (tmp_path / "prepared.json").exists()  # 设置回到初始值，之前准备的结果不再适用


def test_unusable_change_is_refused(tmp_path):
    path = config_path(tmp_path)
    ensure_home_config(tmp_path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        update_settings(path, {"concurrency.max_concurrent_per_gpu": 0})
    assert path.read_bytes() == before and not path.with_name("config.yaml.new").exists()


def test_home_settings_have_nothing_personal_and_never_upload():
    settings = build_home_config(Path("/d/VAT"))
    config = Config.from_dict(settings)
    assert config.web.host == "127.0.0.1" and config.web.easy_mode
    assert config.gpu.allow_cpu_fallback
    assert not config.llm.is_available()
    assert config.embedder.max_nvenc_sessions_per_gpu == settings["embedder"]["max_nvenc_sessions_per_gpu"] == 2
    text = str(settings)
    for private in ("/home/", "/local/", "sk-"):
        assert private not in text
    assert "upload" not in quick_translate.VIDEO_STEPS


@pytest.mark.parametrize("pasted, key", [
    ("  abc123.def \n", "abc123.def"), ("API Key: abc", "abc"), ("“abc”", "abc"), ("密钥：abc", "abc"),
    ("api_key=abc", "abc"), ("Bearer abc", "abc"), ("ab c\nd", "abcd"),
])
def test_pasted_key_is_cleaned(pasted, key):
    assert clean_key(pasted) == key


@pytest.mark.parametrize("raw, expected", [
    ('429 {"error":{"code":"1113","message":"余额不足或无可用资源包,请充值。"}}', "余额用完"),
    ('402 {"error":{"message":"Insufficient Balance"}}', "余额用完"),
    ("Error code: 401 - Authentication Fails, Your api key is invalid", "不认这个密钥"),
    ('429 {"error":{"code":"1302","message":"您当前使用该API的并发数过高"}}', "太忙"),
    ("Error code: 503 - Service overloaded", "故障"),
    ("Error code: 404 - The model `x` does not exist", "更换了模型"),
])
def test_service_errors_are_explained(raw, expected):
    assert expected in str(explain(raw, provider_by_key("zhipu")))


def test_unknown_service_error_is_not_guessed():
    assert explain("something else") is None


def test_free_service_only_picks_models_that_are_really_free():
    choose = translation_service._choose_models
    zhipu, deepseek = provider_by_key("zhipu"), provider_by_key("deepseek")
    chosen = choose(zhipu, ["glm-5.4", "glm-5.3-flash", "glm-4.7-flashx", "glm-4.5-flash"])
    assert chosen[0] == "glm-4.5-flash" and set(chosen) == set(zhipu.free_models)
    assert set(choose(zhipu, ["glm-7", "glm-7-flash"])) == set(zhipu.free_models)  # 名字像也不算
    assert choose(deepseek, ["deepseek-v9-pro", "deepseek-flash"])[0] == "deepseek-flash"
    assert choose(deepseek, ["deepseek-v9-pro"]) == ["deepseek-v9-pro"]


def test_when_free_models_are_gone_the_user_can_fill_in_a_name(monkeypatch):
    asked = []

    def translate_once(provider, base_url, key, model, direct):
        asked.append(model)
        if model != "glm-9-flash":
            raise explain('400 {"error":{"code":"1211","message":"模型不存在，请检查模型代码。"}}', provider)

    monkeypatch.setattr(translation_service, "_list_models", lambda *_: (True, ["glm-9", "glm-9-flash"]))
    monkeypatch.setattr(translation_service, "_translate_once", translate_once)
    zhipu = provider_by_key("zhipu")
    with pytest.raises(translation_service.TranslationServiceError, match="可能会收费") as refused:
        translation_service.connect(zhipu.base_url, "key")
    assert refused.value.action["url"] == "#model" and set(asked) == set(zhipu.free_models)
    assert translation_service.connect(zhipu.base_url, "key", "glm-9-flash")["llm.model"] == "glm-9-flash"


@pytest.mark.parametrize("step, error, expected, can_continue", [
    ("download", "ValueError: 无法读取视频时长，文件可能不完整或不是视频: a.mp4", "打不开", False),
    ("whisper", "RuntimeError: Output file does not contain any stream", "没有声音", False),
    ("whisper", "进程异常终止（task owner 已退出）", "上次没有处理完", True),
    ("whisper", "RuntimeError: Whisper 模型加载失败（model=small）", "检查并修复", True),
    ("embed", "OSError: [Errno 28] No space left on device", "磁盘满了", True),
    ("translate", "翻译失败: Connection error.", "连不上翻译服务", True),
    ("translate", "Error code: 429 - 余额不足或无可用资源包", "余额用完", True),
    ("embed", "奇怪的错误", "处理没有完成", True),
])
def test_failures_are_explained(tmp_path, step, error, expected, can_continue):
    status = SimpleNamespace(value="failed")
    task = SimpleNamespace(step=SimpleNamespace(value=step), status=status, error_message=error)
    job = SimpleNamespace(job_id="1", status=status, error=None)
    # 每次启动都会打印的提示不能被当成失败原因
    jobs = SimpleNamespace(get_log_content=lambda *a, **k: ["LLM 配置不完整，部分功能（智能断句）可能无法使用", "网络=DIRECT"])
    config = SimpleNamespace(llm=SimpleNamespace(base_url="https://open.bigmodel.cn/api/paas/v4"))
    problem = {"can_continue": True} | quick_translate._problem(
        config, job, {step: task}, quick_translate.VIDEO_STEPS, jobs)
    assert expected in problem["message"] and problem["can_continue"] is can_continue


def test_easy_mode_pages_do_not_exist_on_servers():
    from fastapi.testclient import TestClient
    from vat.web.app import app
    from vat.web.deps import get_web_config
    if get_web_config().web.easy_mode:
        pytest.skip("当前配置就是家用版")
    client = TestClient(app)
    for path in ("/start", "/quick", "/api/setup/state", "/api/quick"):
        assert client.get(path).status_code == 404
    assert client.post("/api/setup/quit").status_code == 404


@pytest.mark.parametrize("listen, host, extra, allowed", [
    ("127.0.0.1", "127.0.0.1:8094", {}, True),
    ("127.0.0.1", "192.168.1.5:8094", {}, False),
    ("0.0.0.0", "192.168.1.5:8094", {}, True),
    ("0.0.0.0", "my-nas:8094", {}, True),
    ("0.0.0.0", "[::1]:8094", {}, True),
    ("0.0.0.0", "evil.example:8094", {"origin": "http://evil.example:8094"}, False),  # 域名临时指向本机
    ("127.0.0.1", "127.0.0.1:8094", {"origin": "https://evil.example"}, False),
    ("127.0.0.1", "127.0.0.1:8094", {"sec-fetch-site": "cross-site", "sec-fetch-mode": "no-cors"}, False),  # 嵌在别的网页里
    ("127.0.0.1", "127.0.0.1:8094", {"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate"}, True),  # 点链接打开
])
def test_other_websites_cannot_use_the_program(monkeypatch, listen, host, extra, allowed):
    from fastapi.testclient import TestClient
    from vat.web import app as web
    config = SimpleNamespace(web=SimpleNamespace(host=listen, easy_mode=True, access_password=""))
    monkeypatch.setattr(web, "get_web_config", lambda: config)
    monkeypatch.setattr(web.setup, "get_web_config", lambda: config)
    response = TestClient(web.app).get("/static/easy.css", headers={"host": host, **extra})
    assert response.status_code == (200 if allowed else 403)


@pytest.fixture
def website(monkeypatch):
    """返回一个函数：按给定的设置打开网页。"""
    from fastapi.testclient import TestClient
    from vat.web import app as web

    def open_with(host="0.0.0.0", easy_mode=True, access_password=""):
        config = SimpleNamespace(web=SimpleNamespace(host=host, easy_mode=easy_mode, access_password=access_password))
        monkeypatch.setattr(web, "get_web_config", lambda: config)
        monkeypatch.setattr(web.setup, "get_web_config", lambda: config)
        monkeypatch.setattr(web.setup, "get_environment", lambda: SimpleNamespace(data_dir="/data"))
        return TestClient(web.app, base_url="http://192.168.1.5:8094", follow_redirects=False)
    return open_with


def test_typed_address_opens_the_simple_page(website):
    """用局域网地址打开时，浏览器不发送 Sec-Fetch 头，也要进入简单的页面。"""
    client = website()
    for headers in ({}, {"sec-fetch-site": "none", "sec-fetch-mode": "navigate"}, {"referer": "http://other.lan/"}):
        assert client.get("/", headers=headers).headers["location"] == "/quick"
    # “全部功能”和管理页面里的链接照常打开，不会又跳回来
    for path, headers in (("/?all=1", {}), ("/?page=2", {}), ("/", {"referer": "http://192.168.1.5:8094/tasks"})):
        assert client.get(path, headers=headers).status_code == 200


def test_access_password(website):
    client = website(access_password="密码 1")
    assert client.get("/static/easy.css").status_code == 401
    assert "Basic" in client.get("/api/quick").headers["www-authenticate"]
    assert client.get("/static/easy.css", auth=("", "不对")).status_code == 401
    assert client.get("/static/easy.css", headers={"authorization": "Basic %%%"}).status_code == 401
    assert client.get("/static/easy.css", auth=("谁都行".encode(), "密码 1".encode())).status_code == 200
    assert client.get("/api/setup/ping").status_code == 200  # Docker 用它检查程序是否正常
    own_domain = {"host": "video.example.com"}  # 有密码时可以用自己的域名
    assert client.get("/static/easy.css", headers=own_domain, auth=("".encode(), "密码 1".encode())).status_code == 200
    assert website(easy_mode=False).get("/static/easy.css").status_code == 200  # 没有设置密码的服务器和以前一样


def test_open_to_the_network_without_password_is_refused(website, monkeypatch):
    client = website()
    monkeypatch.setenv("VAT_LISTEN", "0.0.0.0")
    for path in ("/quick", "/api/test-center/config/main", "/api/quick"):
        response = client.get(path)
        assert response.status_code == 403 and "VAT_WEB_PASSWORD" in response.text
    assert client.get("/api/setup/ping").status_code == 200
    monkeypatch.setenv("VAT_LISTEN", "127.0.0.1")
    assert client.get("/static/easy.css").status_code == 200


# ---- 准备：和显卡有关的任何一步失败，都先用处理器做完 ----

class Preparation:
    """一台有显卡、缺显卡组件的电脑。各项都能单独弄坏。"""

    def __init__(self, folder, monkeypatch):
        from vat.services import environment
        self.module, self.free = environment, 100 * 1024 ** 3
        self.gpu_works = self.gpu_works_after_install = False
        self.models, self.unavailable, self.trials = set(), {}, []
        ensure_home_config(folder)
        self.home = environment.Environment(folder, config_path(folder), folder / "models")
        monkeypatch.setattr(environment.shutil, "disk_usage", lambda _p: SimpleNamespace(free=self.free))
        monkeypatch.setattr(environment.shutil, "which", lambda name: name)
        monkeypatch.setattr(environment.hardware, "nvidia_gpus",
                            lambda: [SimpleNamespace(name="GTX", memory_total_mb=8000)])
        monkeypatch.setattr(environment.hardware, "try_asr", self.try_asr)
        monkeypatch.setattr(environment, "download_model", self.download_model)
        monkeypatch.setattr(environment, "model_ready", lambda name, _dir: name in self.models)
        monkeypatch.setattr(environment.GpuComponents, "install", self.install)
        self.install_problem = None
        self.installs = 0

    def try_asr(self, directory, device):
        self.trials.append((Path(directory).name, device))
        return "int8" if device == "cpu" else "float16" if self.gpu_works else None

    def download_model(self, name, *_):
        if name in self.unavailable:
            raise self.unavailable[name]
        self.models.add(name)

    def install(self, progress, cancelled, notify=None):
        self.installs += 1
        progress(1, 2)
        if callable(self.install_problem):
            self.install_problem(cancelled)
        elif self.install_problem:
            raise self.install_problem
        self.gpu_works = self.gpu_works_after_install

    def run(self, repair=False):
        self.home.start(repair)
        self.home._thread.join(20)
        self.settings = Config.from_yaml(str(self.home.config_path)).asr
        return self.home.snapshot()


@pytest.fixture
def preparation(tmp_path, monkeypatch):
    return Preparation(tmp_path, monkeypatch)


def _download_error():
    from vat.utils.downloads import DownloadError
    return DownloadError("下载没有成功")


@pytest.mark.parametrize("problem, reason", [
    (_download_error(), "没有下载成功"),
    (PermissionError(13, "Permission denied"), "杀毒软件"),
    (__import__("zipfile").BadZipFile("x"), "没有装好"),
])
def test_gpu_files_that_cannot_be_installed_do_not_block_the_program(preparation, problem, reason):
    preparation.install_problem = problem
    state = preparation.run()
    assert state["ready"] and not state["error"]
    assert reason in state["summary"] and "检查并修复" in state["summary"]
    assert (preparation.settings.model, preparation.settings.device) == ("small", "cpu")
    assert {step["key"]: step["state"] for step in state["steps"]}["gpu"] == "skipped"  # 不能打勾
    # 网络恢复后点“检查并修复”，用上显卡
    preparation.install_problem, preparation.gpu_works_after_install = None, True
    state = preparation.run(repair=True)
    assert state["ready"] and state["summary"] == "用显卡识别，速度快"
    assert (preparation.settings.model, preparation.settings.device, preparation.settings.compute_type) \
        == ("large-v3-turbo", "auto", "float16")


def test_network_problem_is_retried_without_anyone_clicking(preparation, monkeypatch):
    from vat.utils.downloads import NetworkProblem
    monkeypatch.setattr(preparation.module, "_AUTO_RETRY_SEC", 0.3)
    attempts = []

    def download_model(name, models_dir, progress, cancelled, notify):
        attempts.append(name)
        if len(attempts) == 1:  # 第一次断网
            progress(1, 2)
            time.sleep(0.05)
            progress.step.message += "，现在网速比较慢，可以先去做别的事，下载会一直继续"
            raise NetworkProblem("下载中断了，连不上网络。")
        preparation.models.add(name)

    preparation.module.download_model = download_model
    preparation.home.start()
    deadline = time.monotonic() + 5
    while not preparation.home.error and time.monotonic() < deadline:
        time.sleep(0.01)
    failed = preparation.home.snapshot()
    assert "自动再试" in failed["error"] and not failed["ready"]
    assert not any("一直继续" in step["message"] for step in failed["steps"])
    preparation.home._thread.join(20)
    assert preparation.home.snapshot()["ready"] and attempts[0] == attempts[1]


def test_retry_button_does_not_wait_for_the_next_automatic_try(preparation, monkeypatch):
    from vat.utils.downloads import NetworkProblem
    monkeypatch.setattr(preparation.module, "_AUTO_RETRY_SEC", 60)
    downloaded = preparation.download_model
    preparation.unavailable["small"] = NetworkProblem("下载中断了，连不上网络。")
    preparation.home.start()
    deadline = time.monotonic() + 5
    while (preparation.home.running or not preparation.home.error) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not preparation.home.running  # 页面据此显示“重试”
    preparation.unavailable.clear()
    preparation.home.start()
    preparation.home._thread.join(10)
    assert preparation.home.snapshot()["ready"]
    preparation.models.clear()
    preparation.unavailable["small"] = NetworkProblem("下载中断了，连不上网络。")
    preparation.home.start()
    while not preparation.home._waiting:
        time.sleep(0.01)
    preparation.home.stop()  # 等待时退出程序，不能拖到下一次重试
    assert not preparation.home._thread.is_alive()


def test_waiting_for_gpu_files_can_be_skipped(preparation):
    from vat.utils.downloads import DownloadCancelled

    def wait(cancelled):
        preparation.home.use_processor_now()
        assert cancelled()
        raise DownloadCancelled("下载已取消")

    preparation.install_problem = wait
    state = preparation.run()
    assert state["ready"] and "有空时" in state["summary"] and preparation.settings.device == "cpu"


def test_automatic_retry_keeps_the_choice_to_use_the_processor(preparation, monkeypatch):
    """选了“先用处理器”，下小模型时断网：自动再试时不能又回去下显卡组件。"""
    from vat.utils.downloads import DownloadCancelled, NetworkProblem
    monkeypatch.setattr(preparation.module, "_AUTO_RETRY_SEC", 0.2)
    attempts = []

    def wait(cancelled):
        preparation.home.use_processor_now()
        raise DownloadCancelled("下载已取消")

    def download_model(name, *_):
        attempts.append(name)
        if attempts.count("small") == 1 and name == "small":
            raise NetworkProblem("下载中断了，连不上网络。")
        preparation.models.add(name)

    preparation.install_problem = wait
    preparation.module.download_model = download_model
    state = preparation.run()
    assert state["ready"] and preparation.settings.device == "cpu"
    assert preparation.installs == 1


def test_stopping_the_program_while_downloading_is_not_a_fallback(preparation):
    from vat.utils.downloads import DownloadCancelled

    def stopped(cancelled):
        preparation.home._cancel.set()
        raise DownloadCancelled("下载已取消")

    preparation.install_problem = stopped
    state = preparation.run()
    assert not state["ready"] and state["error"] == "已停止。"


def test_no_room_for_gpu_files_uses_the_processor(preparation):
    preparation.free = 3.5 * 1024 ** 3
    downloaded = preparation.download_model

    def download_model(name, *_):
        downloaded(name)
        preparation.free = 1.5 * 1024 ** 3

    preparation.module.download_model = download_model
    state = preparation.run()
    assert not preparation.installs and "清理出 3 GB" in state["summary"]
    preparation.free, preparation.module.download_model = 9 * 1024 ** 3, downloaded
    state = preparation.run(repair=True)
    assert preparation.installs == 1 and "清理" not in state["summary"]


def test_small_model_is_used_until_the_big_one_arrives(preparation):
    from vat.utils.downloads import NotEnoughSpace
    preparation.gpu_works = True
    preparation.unavailable["large-v3-turbo"] = _download_error()
    assert preparation.run()["error"]  # 什么模型都没有，只能请使用者重试
    preparation.models.add("small")
    state = preparation.run()
    assert state["ready"] and "接着下载" in state["summary"]
    assert (preparation.settings.model, preparation.settings.device) == ("small", "auto")
    preparation.models.clear()
    preparation.unavailable["large-v3-turbo"] = NotEnoughSpace("磁盘空间不够")  # 装得下小的就先用小的
    assert preparation.run(repair=True)["ready"] and preparation.settings.model == "small"
    preparation.unavailable.clear()
    assert preparation.run(repair=True)["ready"] and preparation.settings.model == "large-v3-turbo"


def test_damaged_model_of_the_right_size_is_replaced_automatically(preparation, tmp_path, monkeypatch):
    """使用者不知道要点哪里：试跑不通过时自己核对模型内容，坏了就重新下载。"""
    monkeypatch.setattr(preparation.module.hardware, "nvidia_gpus", lambda: [])
    broken = tmp_path / "models" / "small" / "model.bin"
    broken.parent.mkdir(parents=True)
    broken.write_bytes(b"broken")
    monkeypatch.setattr(preparation.module.hardware, "try_asr",
                        lambda directory, device: None if broken.exists() else "int8")
    monkeypatch.setattr(preparation.module, "damaged_files", lambda files, directory: [broken] if broken.exists() else [])
    state = preparation.run()
    assert state["ready"] and not broken.exists()


def test_gpu_files_are_complete_only_when_every_library_is_there(tmp_path, monkeypatch):
    import zipfile
    from vat.services import components
    gpu = components.GpuComponents(tmp_path / "components" / "gpu")
    libraries = components._GPU_LIBRARIES[components._PLATFORM]

    def fetch_all(files, directory, *_):
        directory.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(directory / files[0].name, "w") as archive:
            for name in (*libraries, "说明.txt"):
                archive.writestr(f"nvidia/cublas/{name}", name * 10)

    monkeypatch.setattr(components, "fetch_all", fetch_all)
    assert not gpu.installed
    gpu.install(lambda *_: None, lambda: False)
    assert gpu.installed and gpu.intact()
    assert {path.name for path in tmp_path.rglob("*") if path.is_file()} == {*libraries, "完成"}
    first = gpu.directory / libraries[0]
    content = first.read_text()
    first.write_text(content[::-1])  # 大小没变，内容坏了
    assert gpu.installed and not gpu.intact()
    first.unlink()
    assert not gpu.installed

    # 下载到一半失败：已下载的部分留着，原来装好的也还在
    gpu.install(lambda *_: None, lambda: False)

    def interrupted(files, directory, *_):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / (files[0].name + ".part")).write_bytes(b"1")
        raise _download_error()

    monkeypatch.setattr(components, "fetch_all", interrupted)
    with pytest.raises(components_error()):
        gpu.install(lambda *_: None, lambda: False)
    assert gpu.intact() and list(tmp_path.rglob("*.part"))


def components_error():
    from vat.utils.downloads import DownloadError
    return DownloadError


def test_waiting_time_follows_the_current_speed(monkeypatch):
    from vat.services import environment
    now = {"time": 0.0}
    monkeypatch.setattr(environment.time, "monotonic", lambda: now["time"])
    step, total, done = environment.Step("model", "下载"), 1600 * 1024 ** 2, 0
    progress = environment._Progress(step)

    def run(seconds, speed):
        nonlocal done
        for _ in range(seconds):
            now["time"] += 1
            done += speed
            progress(int(done), total)

    run(60, 70 * 1024)
    assert "分钟" not in step.message and "网速比较慢" in step.message  # 不显示几百分钟
    run(40, 10 * 1024 ** 2)  # 换到快的地址后马上变准
    assert "大约还要 2 分钟" in step.message


def test_broken_cards_are_skipped_and_the_same_card_is_tried(monkeypatch):
    from vat.utils import hardware
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cards = [SimpleNamespace(index=index, uuid=f"GPU-{index}", name="RTX", memory_total_mb=24000, memory_free_mb=free)
             for index, free in enumerate((24000, 3000, 9000))]
    monkeypatch.setattr(hardware, "get_available_gpus", lambda: cards)
    monkeypatch.setattr(hardware, "get_visible_gpu_ids", lambda: [1, 2])  # 0 号卡初始化失败
    assert [card.index for card in hardware.nvidia_gpus()] == [2, 1]
    used = []
    monkeypatch.setattr(hardware.subprocess, "run", lambda *_a, env, **_k: used.append(env["CUDA_VISIBLE_DEVICES"])
                        or SimpleNamespace(returncode=0, stdout="ok", stderr=""))
    assert hardware.try_asr("/m", "cuda") == "float16" and used == ["GPU-2"]


def test_download_names_are_valid_on_windows():
    name = quick_translate.download_name('a/b:c*?"<>|\\ d. ', "video", True)
    assert name == "a_b_c_______ d（中文字幕）.mp4"


class Jobs:
    """任务管理器的替身：提交后先等待启动，之后才能停止。"""

    def __init__(self):
        self.jobs, self.on_submit = [], lambda: None

    def submit_process_job(self, video_ids, steps):
        from vat.web.jobs import JobConflictError
        self.on_submit()
        if any(job.status.value in ("pending", "running") and set(job.video_ids) & set(video_ids) for job in self.jobs):
            raise JobConflictError(video_ids)
        self.add("running", video_ids)

    def add(self, status, video_ids):
        self.jobs.insert(0, SimpleNamespace(
            job_id=str(len(self.jobs)), task_type="process", video_ids=video_ids, progress=0.5, error=None,
            status=SimpleNamespace(value=status), cancel_requested=False))
        return self.jobs[0]

    def list_jobs(self, limit):
        return list(self.jobs)

    def _refresh_stale_running_jobs(self):
        pass

    def get_log_content(self, *_args, **_options):
        return []

    def cancel_job(self, job_id):
        job = next(job for job in self.jobs if job.job_id == job_id)
        if job.status.value != "running":
            return False
        job.cancel_requested = True
        return True

    def finish(self):
        for job in self.jobs:
            job.status.value = "completed"


@pytest.fixture
def shelf(tmp_path):
    """数据库、上传文件夹和任务管理器。"""
    from vat.database import Database
    db = Database(str(tmp_path / "database.db"), output_base_dir=str(tmp_path / "videos"))
    uploads = tmp_path / "videos" / "_uploads"
    uploads.mkdir(parents=True)
    config = SimpleNamespace(llm=SimpleNamespace(is_available=lambda: True, base_url=""))
    jobs = Jobs()

    def upload(name, content, **options):
        source = uploads / f"{name}.mp4"
        source.write_bytes(content)
        return quick_translate.submit(db, jobs, config, source, name, **(
            {"language": "ja", "translate": True, "burn": True} | options))
    return SimpleNamespace(db=db, uploads=uploads, config=config, jobs=jobs, upload=upload,
                           describe=lambda video_id: quick_translate.describe(db, jobs, config, video_id))


def test_page_shows_when_the_translation_service_cannot_be_reached(shelf):
    video_id = shelf.upload("断网", b"offline")
    trying = "22:01:02 | WARNING  | [GLOBAL] | llm_client | LLM 瞬态错误 (APIConnectionError)，第 1 次请求失败，5.0s 后重试"
    shelf.jobs.get_log_content = lambda *_args, **_options: ["[10%] 正在识别视频场景...", trying]
    assert "正在重试" in shelf.describe(video_id)["message"]
    shelf.jobs.get_log_content = lambda *_args, **_options: [trying, "[20%] 下载完成"]
    assert "正在重试" not in shelf.describe(video_id)["message"]


def test_page_follows_the_progress_written_in_the_log(shelf, tmp_path):
    """只开着“翻译视频”这一页时，进度也要跟着走。"""
    from vat.web.jobs import JobManager
    jobs = JobManager(str(tmp_path / "database.db"), str(tmp_path / "logs"))
    video_id = shelf.upload("进度", b"progress")
    log = tmp_path / "logs" / "job_1.log"
    log.parent.mkdir()
    log.write_text("[TOTAL:12%] [12%] 听写\n" + "普通日志\n" * 60000, encoding="utf-8")
    with jobs._get_connection() as conn:
        conn.execute("""INSERT INTO web_jobs (job_id, video_ids, steps, status, pid, log_file, progress, created_at)
                        VALUES ('1', ?, '["download"]', 'running', ?, ?, 0, '2026-12-31 00:00:00')""",
                     (f'["{video_id}"]', os.getpid(), str(log)))
    percent = lambda: quick_translate.recent(shelf.db, jobs, shelf.config)[0]["percent"]
    assert percent() == 12
    with open(log, "a", encoding="utf-8") as output:
        output.write("[TOTAL:83%] [83%] 压制\n")
    assert percent() == 83


def test_quick_jobs_do_not_translate_titles():
    from vat.pipeline.executor import apply_quick_options
    config = Config.from_dict(build_home_config(Path("/tmp/vat")))
    config.downloader.video_info_translate.enable = config.downloader.scene_identify.enable = True
    apply_quick_options(config, {"language": "en", "translate": True})
    assert not config.downloader.video_info_translate.enable and config.downloader.scene_identify.enable


def test_same_video_under_another_name_uses_the_new_name(shelf):
    """使用者会按刚才选的文件名在列表里找，不能还显示第一次的名字。"""
    content = b"same content" * 1000
    first = shelf.upload("第一次", content)
    shelf.jobs.finish()
    assert shelf.upload("第二次", content) == first and len(shelf.jobs.jobs) == 2
    assert shelf.db.get_video(first).title == "第二次"
    assert [path.name for path in shelf.uploads.iterdir()] == ["第一次.mp4"]  # 相同内容只留一份
    shelf.jobs.finish()

    shelf.config.llm.is_available = lambda: False
    for other in (content, b"other"):
        with pytest.raises(quick_translate.QuickError):
            shelf.upload("第三次", other)
        assert len(list(shelf.uploads.iterdir())) == 1  # 没有提交成功的不占磁盘
    with pytest.raises(quick_translate.QuickError):
        shelf.upload("第一次", content)
    assert (shelf.uploads / "第一次.mp4").exists()  # 已有记录正在用的那一份不能删


def test_videos_with_the_same_beginning_and_size_are_different_videos(shelf):
    beginning = bytes(1024 * 1024)
    ids = [shelf.upload(f"录像{index}", beginning + bytes([index])) for index in (1, 2)]
    assert ids[0] != ids[1]
    assert [shelf.db.get_video(video_id).title for video_id in ids] == ["录像1", "录像2"]
    assert len(list(shelf.uploads.iterdir())) == 2
    shelf.jobs.finish()
    assert shelf.upload("录像2 副本", beginning + b"\x02") == ids[1]  # 再传一次仍认得出来


def test_second_page_cannot_change_a_video_that_is_being_processed(shelf):
    """两个网页几乎同时提交同一个视频：后来的被拒绝，先提交的标题和选项不变。"""
    content, outcome = b"content" * 1000, []
    entered, leave = threading.Event(), threading.Event()
    shelf.jobs.on_submit = lambda: (entered.set(), leave.wait(5))

    def second():
        try:
            shelf.upload("后来的", content, language="en", translate=False)
        except quick_translate.QuickError as exc:
            outcome.append(str(exc))

    first = threading.Thread(target=lambda: outcome.append(shelf.upload("先提交的", content)))
    first.start()
    assert entered.wait(5)
    later = threading.Thread(target=second)
    later.start()
    time.sleep(0.2)
    leave.set()
    first.join(5), later.join(5)
    video = shelf.db.get_video(outcome[0])
    assert video.title == "先提交的" and video.metadata["quick"]["language"] == "ja"
    assert "正在处理" in outcome[1] and len(shelf.jobs.jobs) == 1


def test_stop_reports_what_really_happened(shelf):
    waiting = shelf.jobs.add("pending", ["v1"])
    assert quick_translate.active_job(shelf.jobs, "v1")  # 还没启动的也算正在处理，不能删除
    assert quick_translate.stop(shelf.jobs, "v1", timeout=0.3) is False
    threading.Timer(0.3, lambda: setattr(waiting.status, "value", "running")).start()
    assert quick_translate.stop(shelf.jobs, "v1") and waiting.cancel_requested
    waiting.status.value = "cancelled"
    assert quick_translate.stop(shelf.jobs, "v1")


def test_missing_result_is_not_shown_as_finished_and_can_be_made_again(shelf):
    from vat.models import TaskStatus, TaskStep
    video_id = shelf.upload("旅行", b"content" * 1000)
    folder = shelf.db.storage.video_dir(video_id)
    folder.mkdir()

    def finish():
        for name in ("original.srt", "translated.srt", "final.mp4"):
            (folder / name).write_text("内容")
        for step in quick_translate.VIDEO_STEPS:
            shelf.db.update_task_status(video_id, TaskStep(step), TaskStatus.COMPLETED)
        shelf.jobs.finish()

    def redone():
        quick_translate.resume(shelf.db, shelf.jobs, video_id)
        return [step for step in quick_translate.VIDEO_STEPS if not shelf.db.is_step_satisfied(video_id, TaskStep(step))]

    finish()
    assert shelf.describe(video_id)["state"] == "done"
    for name, steps in (("final.mp4", ["embed"]), ("translated.srt", ["optimize", "translate", "embed"]),
                        ("original.srt", ["whisper", "split", "optimize", "translate", "embed"])):
        (folder / name).unlink()
        state = shelf.describe(video_id)
        assert state["state"] == "stopped" and state["problem"]["continue_label"] == "补做"
        assert redone() == steps  # 只补缺少的部分
        finish()


def test_uploads_without_a_record_are_removed_after_a_day(shelf, monkeypatch):
    from vat.web.routes import setup
    shelf.upload("有记录", b"content" * 1000)
    for name, age in (("昨天没提交", 90000), ("刚读进来", 0)):
        (shelf.uploads / f"{name}.mp4").write_bytes(b"1")
        os.utime(shelf.uploads / f"{name}.mp4", (time.time() - age,) * 2)
    os.utime(shelf.uploads / "有记录.mp4", (time.time() - 90000,) * 2)
    setup._remove_unclaimed_uploads(shelf.db)
    assert {path.stem for path in shelf.uploads.iterdir()} == {"有记录", "刚读进来"}


def test_settings_backup_is_created_when_missing(tmp_path):
    ensure_home_config(tmp_path)
    backup = tmp_path / "config.yaml.bak"
    backup.unlink()
    assert ensure_home_config(tmp_path) == "ok" and backup.exists()


@pytest.mark.skipif("VAT_TEST_ALL_ON_POSTGRES" in os.environ, reason="PostgreSQL 有自己的备份方式")
def test_daily_backup_and_recovery_of_a_damaged_database(tmp_path):
    """写入时断电等原因让数据库坏掉，下次打开自动换回备份，视频记录还在。"""
    from vat.database import Database
    from vat.models import SourceType, Video
    from vat.services.home_config import ensure_home_database
    ensure_home_config(tmp_path)
    path, videos = tmp_path / "database.db", tmp_path / "videos"
    db = Database(str(path), output_base_dir=str(videos))
    db.storage.initialize()
    db.add_video(Video(id="v1", source_type=SourceType.LOCAL, source_url="/x.mp4", title="第一个"))
    for day in range(20260101, 20260109):
        (videos / "_database_backups").mkdir(exist_ok=True)
        (videos / "_database_backups" / f"database-{day}.db").write_bytes(b"old")
    created = db.backup_daily()
    assert created.exists() and db.backup_daily() is None  # 一天一份
    assert len(list(created.parent.iterdir())) == 7
    assert ensure_home_database(tmp_path) == "ok"

    damaged = bytearray(path.read_bytes())
    damaged[:4096] = b"\x00" * 4096
    path.write_bytes(damaged)
    assert ensure_home_database(tmp_path) == "restored"
    assert Database(str(path)).get_video("v1").title == "第一个"
    assert (tmp_path / "database-损坏.db").exists()
