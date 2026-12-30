"""web 测试中心服务层测试。"""

from pathlib import Path

import yaml
import pytest

from vat.config import load_config, write_starter_config
from vat.web.services import test_center as service


def _make_config(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    write_starter_config(str(config_path))
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data["storage"]["database_path"] = str(tmp_path / "db.sqlite3")
    data["storage"]["output_dir"] = str(tmp_path / "outputs")
    data["storage"]["work_dir"] = str(tmp_path / "work")
    data["storage"]["models_dir"] = str(tmp_path / "models")
    data["llm"]["api_key"] = "global-secret-key"
    data["llm"]["base_url"] = "https://global.example/v1"
    data["llm"]["model"] = "global-model"
    data["asr"]["split"]["api_key"] = "split-secret-key"
    data["asr"]["split"]["base_url"] = "https://split.example/v1"
    data["asr"]["split"]["model"] = "split-model"
    data["translator"]["llm"]["api_key"] = "translate-secret-key"
    data["translator"]["llm"]["base_url"] = "https://translate.example/v1"
    data["translator"]["llm"]["model"] = "translate-model"
    data["translator"]["llm"]["optimize"]["api_key"] = "opt-secret-key"
    data["translator"]["llm"]["optimize"]["base_url"] = "https://opt.example/v1"
    data["translator"]["llm"]["optimize"]["model"] = "opt-model"
    data["downloader"]["scene_identify"]["api_key"] = "scene-secret-key"
    data["downloader"]["scene_identify"]["base_url"] = "https://scene.example/v1"
    data["downloader"]["scene_identify"]["model"] = "scene-model"
    data["downloader"]["video_info_translate"]["api_key"] = "video-secret-key"
    data["downloader"]["video_info_translate"]["base_url"] = "https://video.example/v1"
    data["downloader"]["video_info_translate"]["model"] = "video-model"
    config_path.write_text(
        yaml.dump(data, allow_unicode=True, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )
    return config_path, load_config(str(config_path))


def test_list_llm_targets_returns_all_stage_targets(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    monkeypatch.setattr("vat.web.services.test_center.get_web_config", lambda: config)

    payload = service.list_llm_targets()

    assert [item["id"] for item in payload["targets"]] == [
        "global",
        "split",
        "translate",
        "optimize",
        "scene_identify",
        "video_info_translate",
    ]
    assert payload["targets"][0]["api_key_masked"].startswith("glo")


def test_run_llm_connectivity_test_includes_curl_reproduction(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    monkeypatch.setattr("vat.web.services.test_center.get_web_config", lambda: config)
    monkeypatch.setattr(
        "vat.web.services.test_center.call_llm",
        lambda **kwargs: type(
            "Resp",
            (),
            {"choices": [type("Choice", (), {"message": type("Msg", (), {"content": "OK"})()})()]},
        )(),
    )

    payload = service.run_llm_connectivity_test("translate")

    assert payload["ok"] is True
    assert payload["reproduction"]["endpoint"].endswith("/chat/completions")
    assert "curl -X POST" in payload["reproduction"]["curl_command"]
    assert "translate-model" in payload["reproduction"]["curl_command"]
    assert "Reply with EXACTLY OK" in payload["reproduction"]["curl_command"]
    serialized = str(payload)
    assert "translate-secret-key" not in serialized
    assert "Bearer <API_KEY>" in payload["reproduction"]["curl_command"]


def test_form_update_preserves_yaml_comments(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "# keep this comment\nstorage:\n  # keep nested comment\n  work_dir: /tmp/original\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("vat.web.services.test_center._resolve_active_config_path", lambda: config_path)
    monkeypatch.setattr("vat.web.services.test_center.Config.from_dict", lambda data: data)
    monkeypatch.setattr("vat.web.services.test_center._reload_web_runtime", lambda path: None)

    service.save_main_config_form_data({"storage.work_dir": "/tmp/changed"})
    text = config_path.read_text(encoding="utf-8")
    assert "# keep this comment" in text
    assert "# keep nested comment" in text


def test_network_connectivity_reports_proxy_failure_and_direct_fallback(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    config.proxy.overrides["downloader"] = "http://proxy:8080"
    config.proxy.candidates.pop("downloader", None)
    monkeypatch.setattr("vat.web.services.test_center.get_web_config", lambda: config)
    calls = []

    class Response:
        status_code = 200
        url = "https://example.com/robots.txt"

    class Session:
        def __init__(self):
            self.trust_env = True
            self.proxies = {}
        def get(self, *args, **kwargs):
            calls.append(dict(proxies=self.proxies, trust_env=self.trust_env))
            if self.proxies:
                raise __import__("requests").RequestException("proxy down")
            return Response()
        def close(self):
            pass

    monkeypatch.setattr("vat.web.services.test_center.requests.Session", Session)
    payload = service.run_network_connectivity_test("custom", url="https://example.com/robots.txt", stage="downloader")

    assert payload["ok"] is False
    assert payload["direct_fallback"]["ok"] is True
    assert payload["diagnosis"].startswith("代理路由失败")
    assert calls == [
        {"proxies": {"http": "http://proxy:8080", "https": "http://proxy:8080"}, "trust_env": False},
        {"proxies": {}, "trust_env": False},
    ]


def test_list_network_targets_is_stable(monkeypatch):
    payload = service.list_network_targets()
    assert [item["id"] for item in payload["targets"]] == ["youtube", "huggingface", "translate", "bilibili"]


def test_list_network_routes_masks_proxy_credentials_and_inherited_direct(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    config.proxy.http_proxy = ""
    config.proxy.overrides = {"translate": "http://user:secret@proxy.example:8080", "llm": "direct"}
    config.proxy.candidates = {
        "downloader": ["http://first:8080", "http://second:8080"],
        "split": ["http://stale-candidate:8080"],
    }
    monkeypatch.setattr(service, "get_web_config", lambda: config)
    monkeypatch.setattr(service, "_local_network_proxy_urls", lambda: ["http://127.0.0.1:26962"])

    result = service.list_network_routes()
    stages = {item["stage"]: item for item in result["stages"]}
    serialized = service.json.dumps(result)

    assert "secret" not in serialized
    assert "user:" not in serialized
    assert stages["translate"]["proxy_candidates"] == ["http://***@proxy.example:8080"]
    assert stages["split"]["route_id"] == "inherit"
    assert stages["split"]["effective_route"] == "direct"
    assert stages["downloader"]["route_id"].startswith("proxy-")
    assert stages["downloader"]["proxy_candidates"] == ["http://first:8080", "http://second:8080"]
    assert [item["id"] for item in result["options"][:2]] == ["inherit", "direct"]
    assert any(item["label"] == "http://127.0.0.1:26962" for item in result["options"])
    assert not any(item["label"] == "***" for item in result["options"])


def test_local_network_proxy_urls_only_lists_listening_known_ports(monkeypatch):
    probed = []

    def connect(address, timeout):
        probed.append(address)
        assert timeout <= 0.05
        if address[1] != 26962:
            raise ConnectionRefusedError()
        return __import__("contextlib").nullcontext()

    monkeypatch.setattr(service.socket, "create_connection", connect)
    assert service._local_network_proxy_urls() == ["http://127.0.0.1:26962"]
    assert all(address[0] == "127.0.0.1" for address in probed)
    assert len(probed) == 12


def test_network_route_choices_do_not_duplicate_localhost_port_alias(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    config.proxy.http_proxy = "http://localhost:26962"
    monkeypatch.setattr(service, "get_web_config", lambda: config)
    monkeypatch.setattr(service, "_local_network_proxy_urls", lambda: ["http://127.0.0.1:26962"])
    options = service.list_network_routes()["options"]
    assert len([item for item in options if "26962" in item["label"]]) == 1


@pytest.mark.parametrize("route_id", ["inherit", "direct", "authenticated"])
def test_save_network_route_preserves_comments_and_backup(monkeypatch, tmp_path, route_id):
    config_path, _ = _make_config(tmp_path)
    parser = service.YAML(typ="rt")
    data = parser.load(config_path.read_text(encoding="utf-8"))
    data.pop("proxy")
    output = service.StringIO()
    parser.dump(data, output)
    text = output.getvalue() + (
        "# preserve network comments\nproxy:\n"
        "  http_proxy: http://global:8080 # global comment\n"
        "  downloader: http://first:8080 # stage comment\n"
        "  llm: http://user:secret@authenticated:8080\n"
        "  candidates:\n"
        "    downloader: [http://first:8080, http://second:8080] # candidate comment\n"
    )
    config_path.write_text(text, encoding="utf-8")
    runtime = {"config": load_config(str(config_path))}
    monkeypatch.setattr(service, "_resolve_active_config_path", lambda: config_path)
    monkeypatch.setattr(service, "get_web_config", lambda: runtime["config"])
    monkeypatch.setattr(service, "_local_network_proxy_urls", lambda: [])
    monkeypatch.setattr(service, "_reload_web_runtime", lambda path: runtime.update(config=load_config(str(path))))
    if route_id == "authenticated":
        route_id = next(item["id"] for item in service.list_network_routes()["options"] if "authenticated" in item["label"])

    result = service.save_network_route("downloader", route_id)
    saved_text = config_path.read_text(encoding="utf-8")
    saved = yaml.safe_load(saved_text)
    assert "# preserve network comments" in saved_text
    assert "# global comment" in saved_text
    assert "# stage comment" in saved_text
    assert "# candidate comment" in saved_text
    assert result["backup"]["name"].endswith(".bak")
    assert "applied_updates" not in result
    assert "secret" not in service.json.dumps(result)
    if route_id == "inherit":
        assert saved["proxy"]["downloader"] == ""
        assert saved["proxy"]["candidates"]["downloader"] == []
        assert runtime["config"].get_stage_proxy_candidates("downloader") == ["http://global:8080"]
    elif route_id == "direct":
        assert saved["proxy"]["downloader"] == "direct"
        assert saved["proxy"]["candidates"]["downloader"] == ["http://first:8080", "http://second:8080"]
        assert runtime["config"].get_stage_proxy_candidates("downloader") == []
    else:
        assert saved["proxy"]["downloader"] == "http://user:secret@authenticated:8080"
        assert saved["proxy"]["candidates"]["downloader"] == [
            "http://user:secret@authenticated:8080", "http://first:8080", "http://second:8080",
        ]


def test_save_network_route_rejects_unknown_route_without_writing(monkeypatch, tmp_path):
    config_path, config = _make_config(tmp_path)
    monkeypatch.setattr(service, "get_web_config", lambda: config)
    monkeypatch.setattr(service, "_local_network_proxy_urls", lambda: [])
    monkeypatch.setattr(service, "save_main_config_form_data", lambda updates: pytest.fail("must not save"))
    with pytest.raises(ValueError, match="未知网络阶段"):
        service.save_network_route("not-a-stage", "direct")
    with pytest.raises(ValueError, match="出口已不可用"):
        service.save_network_route("downloader", "unknown-choice")


@pytest.mark.parametrize("stage, expected_host", [
    ("split", "split.example"), ("optimize", "opt.example"),
    ("scene_identify", "scene.example"), ("video_info_translate", "video.example"),
])
def test_network_llm_stage_uses_its_endpoint_and_credentials(monkeypatch, tmp_path, stage, expected_host):
    _, config = _make_config(tmp_path)
    monkeypatch.setattr(service, "get_web_config", lambda: config)
    calls = []

    def request(url, proxy, headers, **kwargs):
        calls.append((url, headers))
        return {"ok": True, "status_code": 200, "reachable": True}

    monkeypatch.setattr(service, "_network_request", request)
    result = service.run_network_connectivity_test("translate", stage=stage)
    assert result["ok"]
    assert calls[0][0] == f"https://{expected_host}/v1/models"
    assert calls[0][1]["Authorization"].startswith("Bearer ")
    assert "secret-key" not in service.json.dumps(result)


@pytest.mark.parametrize("target_id, stage", [("youtube", "translate"), ("bilibili", "split"), ("translate", "uploader")])
def test_network_builtin_rejects_wrong_stage_without_request(monkeypatch, tmp_path, target_id, stage):
    _, config = _make_config(tmp_path)
    monkeypatch.setattr(service, "get_web_config", lambda: config)
    monkeypatch.setattr(service, "_network_request", lambda *args, **kwargs: pytest.fail("must not request"))
    result = service.run_network_connectivity_test(target_id, stage=stage)
    assert not result["ok"]
    assert result["error"]["message"] == "测试目标与业务阶段不匹配"


def test_custom_network_url_never_receives_llm_credentials(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    monkeypatch.setattr(service, "get_web_config", lambda: config)

    def request(url, proxy, headers, **kwargs):
        assert url == "https://unrelated.example/health"
        assert "Authorization" not in headers
        return {"ok": True, "status_code": 200}

    monkeypatch.setattr(service, "_network_request", request)
    assert service.run_network_connectivity_test("custom", url="https://unrelated.example/health", stage="translate")["ok"]


def test_llm_network_test_does_not_claim_unsupported_candidate_fallback(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    config.proxy.overrides["translate"] = "http://actual-runtime:8080"
    config.proxy.candidates["translate"] = ["http://would-succeed-but-unused:8080"]
    monkeypatch.setattr(service, "get_web_config", lambda: config)
    monkeypatch.setattr(service, "_local_network_proxy_urls", lambda: [])
    calls = []

    def request(url, proxy, headers, **kwargs):
        calls.append(proxy)
        return {"ok": False, "status_code": None, "reachable": False}

    monkeypatch.setattr(service, "_network_request", request)
    result = service.run_network_connectivity_test("translate")
    assert not result["ok"]
    assert calls == ["http://actual-runtime:8080", None]
    stage = next(item for item in service.list_network_routes()["stages"] if item["stage"] == "translate")
    assert stage["proxy_candidates"] == ["http://actual-runtime:8080"]


def test_uploader_network_test_inherits_host_proxy_when_unconfigured(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    config.proxy.http_proxy = ""
    config.proxy.overrides.clear()
    config.proxy.candidates.clear()
    monkeypatch.setenv("HTTP_PROXY", "http://must-not-use:8080")
    monkeypatch.setattr(service, "get_web_config", lambda: config)
    monkeypatch.setattr(service, "_local_network_proxy_urls", lambda: [])

    def request(url, proxy, headers, *, inherit_env=False):
        assert proxy is None
        assert inherit_env is True
        return {"ok": True, "status_code": 200}

    monkeypatch.setattr(service, "_network_request", request)
    assert service.run_network_connectivity_test("bilibili")["route"] == "environment"
    stage = next(item for item in service.list_network_routes()["stages"] if item["stage"] == "uploader")
    assert stage["route_id"] == "inherit"
    assert stage["effective_route"] == "environment"


def test_network_connectivity_distinguishes_reachable_http_error_and_masks_secrets(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    config.proxy.overrides["downloader"] = "http://user:secret@proxy.example:8080"
    config.proxy.candidates.pop("downloader", None)
    monkeypatch.setattr("vat.web.services.test_center.get_web_config", lambda: config)

    class Response:
        status_code = 403
        url = "https://example.com/robots.txt?token=must-not-leak"

    class Session:
        def __init__(self):
            self.trust_env = True
            self.proxies = {}

        def get(self, *args, **kwargs):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr("vat.web.services.test_center.requests.Session", Session)
    payload = service.run_network_connectivity_test(
        "custom",
        url="https://example.com/robots.txt?token=must-not-leak",
        stage="downloader",
    )

    assert payload["ok"] is False
    assert payload["effective"]["reachable"] is True
    assert payload["effective"]["usable"] is False
    assert payload["url"] == "https://example.com/robots.txt"
    assert "must-not-leak" not in service.json.dumps(payload)
    assert payload["proxy"] == "http://***@proxy.example:8080"


def test_network_connectivity_uses_proxy_candidates_and_direct_fallback(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    config.proxy.overrides.pop("downloader", None)
    config.proxy.http_proxy = ""
    config.proxy.candidates["downloader"] = [
        "http://bad:8080",
        "http://good:8080",
    ]
    monkeypatch.setattr("vat.web.services.test_center.get_web_config", lambda: config)
    calls = []

    class Response:
        status_code = 200
        url = "https://example.com/robots.txt"

    class Session:
        def __init__(self):
            self.trust_env = True
            self.proxies = {}

        def get(self, *args, **kwargs):
            calls.append(dict(proxies=self.proxies, trust_env=self.trust_env))
            if self.proxies.get("http") == "http://bad:8080":
                raise __import__("requests").RequestException("first exit down")
            return Response()

        def close(self):
            pass

    monkeypatch.setattr("vat.web.services.test_center.requests.Session", Session)
    payload = service.run_network_connectivity_test(
        "custom", url="https://example.com/robots.txt", stage="downloader"
    )

    assert payload["ok"] is True
    assert payload["route"] == "proxy"
    assert payload["proxy"] == "http://good:8080"
    assert payload["proxy_candidates"] == ["http://bad:8080", "http://good:8080"]
    assert [item["proxy"] for item in payload["proxy_attempts"]] == [
        "http://bad:8080", "http://good:8080"
    ]
    assert calls == [
        {"proxies": {"http": "http://bad:8080", "https": "http://bad:8080"}, "trust_env": False},
        {"proxies": {"http": "http://good:8080", "https": "http://good:8080"}, "trust_env": False},
    ]


def test_network_connectivity_explicit_direct_override_ignores_candidates(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    config.proxy.overrides["downloader"] = "direct"
    config.proxy.candidates["downloader"] = ["http://must-not-use:8080"]
    monkeypatch.setattr("vat.web.services.test_center.get_web_config", lambda: config)

    class Response:
        status_code = 200
        url = "https://example.com/robots.txt"

    class Session:
        def __init__(self):
            self.trust_env = True
            self.proxies = {}
        def get(self, *args, **kwargs):
            assert self.proxies == {}
            assert self.trust_env is False
            return Response()
        def close(self):
            pass

    monkeypatch.setattr("vat.web.services.test_center.requests.Session", Session)
    payload = service.run_network_connectivity_test(
        "custom", url="https://example.com/robots.txt", stage="downloader"
    )

    assert payload["ok"] is True
    assert payload["route"] == "direct"
    assert payload["proxy_candidates"] == []
    assert payload["direct_fallback"] is None


def test_network_connectivity_inherits_host_proxy_when_stage_unconfigured(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    config.proxy.http_proxy = ""
    config.proxy.overrides.clear()
    config.proxy.candidates.clear()
    monkeypatch.setattr("vat.web.services.test_center.get_web_config", lambda: config)
    calls = []

    class Response:
        status_code = 204
        url = "https://example.com/health"

    class Session:
        def __init__(self):
            self.trust_env = False
            self.proxies = {}

        def get(self, *args, **kwargs):
            calls.append({"trust_env": self.trust_env, "proxies": dict(self.proxies)})
            return Response()

        def close(self):
            pass

    monkeypatch.setattr("vat.web.services.test_center.requests.Session", Session)
    payload = service.run_network_connectivity_test(
        "custom", url="https://example.com/health", stage="downloader"
    )

    assert payload["ok"] is True
    assert payload["route"] == "environment"
    assert calls == [{"trust_env": True, "proxies": {}}]


def test_build_prompt_preview_translate_masks_api_key(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    monkeypatch.setattr("vat.web.services.test_center.get_web_config", lambda: config)

    payload = service.build_prompt_preview("translate")

    assert payload["stage"] == "translate"
    assert payload["request"]["api_key"] == "***"
    assert payload["request"]["api_key_masked"].startswith("tra")
    assert payload["request"]["messages"][0]["role"] == "system"


def test_build_prompt_preview_split_applies_override_text(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    monkeypatch.setattr("vat.web.services.test_center.get_web_config", lambda: config)

    payload = service.build_prompt_preview("split", {"text": "自定义断句文本", "scene_prompt": "自定义场景"})

    assert payload["effective_input"]["text"] == "自定义断句文本"
    assert payload["effective_input"]["scene_prompt"] == "自定义场景"
    assert "自定义断句文本" in payload["request"]["messages"][1]["content"]


def test_save_main_config_text_creates_backup_and_reloads(monkeypatch, tmp_path):
    config_path, _ = _make_config(tmp_path)
    original_text = config_path.read_text(encoding="utf-8")
    updated_text = original_text.replace("global-model", "global-model-updated")
    reloaded = {}

    monkeypatch.setattr("vat.web.services.test_center._resolve_active_config_path", lambda: config_path)
    monkeypatch.setattr(
        "vat.web.services.test_center._reload_web_runtime",
        lambda path: reloaded.update({"path": str(path)}),
    )

    result = service.save_main_config_text(updated_text)

    assert config_path.read_text(encoding="utf-8") == updated_text
    assert result["backup"]["name"].endswith(".bak")
    assert reloaded["path"] == str(config_path)
    assert len(result["backups"]) == 1


def test_get_main_config_editor_state_returns_structured_data(monkeypatch, tmp_path):
    config_path, _ = _make_config(tmp_path)
    monkeypatch.setattr("vat.web.services.test_center._resolve_active_config_path", lambda: config_path)

    payload = service.get_main_config_editor_state()

    assert payload["structured_data"]["storage"]["work_dir"] == str(tmp_path / "work")
    work_dir_item = next(item for item in payload["reference_items"] if item["path"] == "storage.work_dir")
    assert work_dir_item["source"] == "显式配置"


def test_get_main_config_editor_state_marks_missing_field_as_default_or_inherited(monkeypatch, tmp_path):
    config_path, _ = _make_config(tmp_path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data["downloader"]["scene_identify"].pop("api_key", None)
    config_path.write_text(
        yaml.dump(data, allow_unicode=True, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )
    monkeypatch.setattr("vat.web.services.test_center._resolve_active_config_path", lambda: config_path)

    payload = service.get_main_config_editor_state()

    item = next(item for item in payload["reference_items"] if item["path"] == "downloader.scene_identify.api_key")
    assert item["source"] == "默认/继承"


def test_save_main_config_form_data_updates_nested_values(monkeypatch, tmp_path):
    config_path, _ = _make_config(tmp_path)
    reloaded = {}
    monkeypatch.setattr("vat.web.services.test_center._resolve_active_config_path", lambda: config_path)
    monkeypatch.setattr("vat.web.services.test_center._reload_web_runtime", lambda path: reloaded.update({"path": str(path)}))

    result = service.save_main_config_form_data({
        "storage.work_dir": "/tmp/changed-work",
        "asr.split.enable": False,
    })

    updated = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert updated["storage"]["work_dir"] == "/tmp/changed-work"
    assert updated["asr"]["split"]["enable"] is False
    assert result["backup"]["name"].endswith(".bak")
    assert reloaded["path"] == str(config_path)


def test_save_main_config_form_data_uses_overlay_config_when_source_is_default(monkeypatch, tmp_path):
    source_default = tmp_path / "default.yaml"
    source_default.write_text("storage:\n  work_dir: /src/work\n", encoding="utf-8")
    save_target = tmp_path / "config.yaml"
    monkeypatch.setattr(
        "vat.web.services.test_center._resolve_main_config_io_paths",
        lambda: {"source_path": source_default, "save_path": save_target},
    )
    monkeypatch.setattr("vat.web.services.test_center.Config.from_dict", lambda data: data)
    monkeypatch.setattr("vat.web.services.test_center._reload_web_runtime", lambda path: None)

    result = service.save_main_config_form_data({"storage.work_dir": "/dst/work"})

    saved = yaml.safe_load(save_target.read_text(encoding="utf-8"))
    assert saved["storage"]["work_dir"] == "/dst/work"
    assert result["save_path"] == str(save_target)
    assert result["source_path"] == str(source_default)


def test_get_upload_config_editor_state_returns_reference_items(monkeypatch, tmp_path):
    upload_path = tmp_path / "upload.yaml"
    upload_path.write_text("bilibili:\n  default_tid: 21\n", encoding="utf-8")
    monkeypatch.setattr("vat.web.services.test_center._resolve_upload_config_path", lambda: upload_path)

    payload = service.get_upload_config_editor_state()

    assert payload["path"] == str(upload_path)
    assert payload["structured_data"]["bilibili"]["default_tid"] == 21
    assert payload["reference_items"][0]["path"].startswith("bilibili")
    item = next(item for item in payload["reference_items"] if item["path"] == "bilibili.default_tid")
    assert item["source"] == "显式配置"


def test_save_upload_config_text_creates_backup(monkeypatch, tmp_path):
    upload_path = tmp_path / "upload.yaml"
    upload_path.write_text("bilibili:\n  default_tid: 21\n", encoding="utf-8")
    monkeypatch.setattr("vat.web.services.test_center._resolve_upload_config_path", lambda: upload_path)

    result = service.save_upload_config_text("bilibili:\n  default_tid: 22\n")

    assert upload_path.read_text(encoding="utf-8") == "bilibili:\n  default_tid: 22\n"
    assert result["backup"]["name"].endswith(".bak")
    assert len(result["backups"]) == 1


def test_save_upload_config_form_data_updates_nested_values(monkeypatch, tmp_path):
    upload_path = tmp_path / "upload.yaml"
    upload_path.write_text(
        "bilibili:\n  default_tid: 21\n  auto_cover: true\n  templates:\n    title: ${translated_title}\n    description: ${translated_desc}\n    custom_vars: {}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("vat.web.services.test_center._resolve_upload_config_path", lambda: upload_path)

    result = service.save_upload_config_form_data({
        "bilibili.default_tid": 22,
        "bilibili.auto_cover": False,
        "bilibili.templates.title": "新标题模板",
    })

    updated = yaml.safe_load(upload_path.read_text(encoding="utf-8"))
    assert updated["bilibili"]["default_tid"] == 22
    assert updated["bilibili"]["auto_cover"] is False
    assert updated["bilibili"]["templates"]["title"] == "新标题模板"
    assert result["backup"]["name"].endswith(".bak")


def test_run_whisper_check_returns_detailed_structure(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    monkeypatch.setattr("vat.web.services.test_center.get_web_config", lambda: config)
    monkeypatch.setattr("vat.web.services.test_center._ensure_sample_audio", lambda: tmp_path / "sample.wav")
    monkeypatch.setattr("vat.web.services.test_center._ensure_sample_video", lambda: tmp_path / "sample.mp4")
    monkeypatch.setattr(
        "vat.web.services.test_center.get_available_gpus",
        lambda: [type("GPU", (), {"__dict__": {"index": 0, "name": "RTX", "memory_free_mb": 16000}})()],
    )
    monkeypatch.setattr("vat.web.services.test_center.is_cuda_available", lambda: True)
    monkeypatch.setattr("vat.web.services.test_center.resolve_faster_whisper_repo_id", lambda model_name: f"repo/{model_name}")
    monkeypatch.setattr("vat.web.services.test_center.has_local_whisper_cache", lambda model_name, download_root: True)
    monkeypatch.setattr("vat.web.services.test_center.can_access_huggingface", lambda timeout_seconds=5.0: False)
    gpu_reads = iter([
        type("GPU", (), {"memory_used_mb": 1000})(),
        type("GPU", (), {"memory_used_mb": 1600})(),
        type("GPU", (), {"memory_used_mb": 2100})(),
    ])
    monkeypatch.setattr("vat.web.services.test_center.get_gpu_info", lambda gpu_id: next(gpu_reads, type("GPU", (), {"memory_used_mb": 2100})()))

    class FakeWhisper:
        def __init__(self, **kwargs):
            self.device = "cuda"
            self.gpu_id = 0
            self.model_name = kwargs["model_name"]
            self.download_root = kwargs["download_root"]
            self.model = None

        def _ensure_model_loaded(self):
            self.model = object()

        def asr_audio(self, audio_path, language=None):
            return type("ASRResult", (), {"segments": [type("Seg", (), {"text": "测试文本", "start_time": 0, "end_time": 1000})()]})()

    monkeypatch.setattr("vat.web.services.test_center.WhisperASR", FakeWhisper)

    payload = service.run_whisper_check()

    assert payload["ok"] is True
    assert payload["model_source"]["repo_id"] == f"repo/{config.asr.model}"
    assert payload["model_source"]["local_cache_available"] is True
    assert payload["gpu"]["cuda_available"] is True
    assert payload["load"]["ok"] is True
    assert payload["transcription"]["segments"] == 1
    assert payload["load"]["memory"]["peak_used_mb"] >= 1000
    assert payload["transcription"]["memory"]["peak_used_mb"] >= 1000


def test_run_whisper_check_marks_oom_on_transcription_failure(monkeypatch, tmp_path):
    _, config = _make_config(tmp_path)
    monkeypatch.setattr("vat.web.services.test_center.get_web_config", lambda: config)
    monkeypatch.setattr("vat.web.services.test_center._ensure_sample_audio", lambda: tmp_path / "sample.wav")
    monkeypatch.setattr("vat.web.services.test_center._ensure_sample_video", lambda: tmp_path / "sample.mp4")
    monkeypatch.setattr("vat.web.services.test_center.get_available_gpus", lambda: [])
    monkeypatch.setattr("vat.web.services.test_center.get_gpu_info", lambda gpu_id: None)
    monkeypatch.setattr("vat.web.services.test_center.is_cuda_available", lambda: True)
    monkeypatch.setattr("vat.web.services.test_center.resolve_faster_whisper_repo_id", lambda model_name: f"repo/{model_name}")
    monkeypatch.setattr("vat.web.services.test_center.has_local_whisper_cache", lambda model_name, download_root: True)
    monkeypatch.setattr("vat.web.services.test_center.can_access_huggingface", lambda timeout_seconds=5.0: True)

    class FakeWhisper:
        def __init__(self, **kwargs):
            self.device = "cuda"
            self.gpu_id = 0
            self.model = None

        def _ensure_model_loaded(self):
            self.model = object()

        def asr_audio(self, audio_path, language=None):
            raise RuntimeError("CUDA out of memory while allocating tensor")

    monkeypatch.setattr("vat.web.services.test_center.WhisperASR", FakeWhisper)

    payload = service.run_whisper_check()

    assert payload["ok"] is False
    assert payload["transcription"]["oom"] is True


def test_keys_are_not_sent_anywhere_when_no_address_is_configured(monkeypatch):
    monkeypatch.setattr(service, "_get_target_secret", lambda _stage, name: "" if name == "base_url" else "sk-secret")
    monkeypatch.setattr(service, "_network_request", lambda *_args, **_kwargs: pytest.fail("不应该发出请求"))
    result = service.run_network_connectivity_test("translate")
    assert not result["ok"] and "接口地址" in result["error"]["message"]
