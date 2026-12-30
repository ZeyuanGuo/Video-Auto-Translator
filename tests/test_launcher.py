"""双击桌面图标：第一次打开、重复双击、端口被占、上次异常退出、程序损坏后重试。

启动器和网页服务都用真的进程，浏览器换成一个只记下网址的脚本，电脑处于断网状态。
"""

import http.server
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from vat import launcher
from vat.services.home_config import config_path, ensure_home_config, update_settings
from vat.utils import process

ROOT = Path(launcher.__file__).resolve().parent.parent
pytestmark = [pytest.mark.timeout(120), pytest.mark.skipif(sys.platform != "linux", reason="在 Linux 上模拟")]

_OFFLINE = """
import os, socket, sys
_connect = socket.socket.connect
def connect(self, address):
    if self.family != socket.AF_UNIX and address[0] not in ("127.0.0.1", "::1"):
        raise OSError("断网")
    return _connect(self, address)
socket.socket.connect = connect
if os.path.exists(os.environ["VAT_TEST_BROKEN"]) and "web" in sys.orig_argv:
    sys.exit("缺少文件")
"""


def fetch(url: str, method: str = "GET", headers=None) -> bytes:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(urllib.request.Request(url, method=method, headers=headers or {}), timeout=10).read()


def eventually(check, seconds: float = 60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.1)
    raise AssertionError("等待超时")


class Computer:
    def __init__(self, directory: Path):
        self.data = directory / "数据"
        self.opened = directory / "opened.txt"
        self.broken = directory / "broken"
        site = directory / "site"
        site.mkdir()
        (site / "sitecustomize.py").write_text(_OFFLINE, encoding="utf-8")
        browser = directory / "browser.sh"
        browser.write_text(f'#!/bin/sh\necho "$1" >> "{self.opened}"\n')
        browser.chmod(0o755)
        self.env = dict(os.environ, VAT_DATA_DIR=str(self.data), BROWSER=str(browser), HOME=str(directory),
                        PYTHONPATH=f"{site}:{ROOT}", CUDA_VISIBLE_DEVICES="", VAT_TEST_BROKEN=str(self.broken),
                        http_proxy="http://127.0.0.1:9", https_proxy="http://127.0.0.1:9")
        self.env.pop("no_proxy", None)
        ensure_home_config(self.data)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        update_settings(config_path(self.data), {"web.port": self.port})

    def double_click(self, *arguments) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, "-m", "vat.launcher", *arguments], env=self.env, cwd=self.data)

    def pages(self):
        return self.opened.read_text().split() if self.opened.exists() else []

    def follow(self, index: int = 0) -> dict:
        """像浏览器一样停在“正在打开”页面上，直到它给出结果。"""
        page = eventually(lambda: self.pages()[index:index + 1])[0]
        if page.endswith("/quick"):  # 双击时程序已经在运行
            return {"url": page}
        assert "正在打开" in fetch(page).decode()
        return eventually(lambda: json.loads(fetch(page + "state")))

    def servers(self):
        marker = str(config_path(self.data)).encode()
        found = []
        for entry in Path("/proc").iterdir():
            try:
                if entry.name.isdigit() and marker in (entry / "cmdline").read_bytes():
                    found.append(int(entry.name))
            except OSError:
                pass
        return found


@pytest.fixture
def computer(tmp_path):
    machine = Computer(tmp_path)
    yield machine
    for pid in machine.servers():
        os.kill(pid, signal.SIGKILL)


def test_first_open_then_open_again_and_stop(computer):
    first = computer.double_click()
    state = computer.follow()
    assert state == {"url": f"http://127.0.0.1:{computer.port}/quick"}
    assert first.wait(20) == 0
    assert "视频翻译" in fetch(state["url"]).decode()

    assert computer.double_click().wait(20) == 0
    assert computer.pages()[1:] == [state["url"]]  # 已在运行：直接打开网页，不再启动一次
    assert len(computer.servers()) == 1

    assert computer.double_click("--stop").wait(30) == 0
    assert computer.servers() == []
    assert computer.double_click("--stop").wait(30) == 0  # 没有运行时也不报错


def test_impatient_clicks_start_one_server(computer):
    clicks = [computer.double_click() for _ in range(3)]
    with ThreadPoolExecutor(3) as browsers:  # 每次双击都会打开一个网页，三个同时开着
        urls = {state["url"] for state in browsers.map(computer.follow, range(3))}
    assert urls == {f"http://127.0.0.1:{computer.port}/quick"}
    assert [click.wait(30) for click in clicks] == [0, 0, 0]
    assert len(computer.servers()) == 1


def test_port_used_by_another_program(computer):
    class Other(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"app": "other"}')

        def log_message(self, *_):
            pass

    other = http.server.ThreadingHTTPServer(("127.0.0.1", computer.port), Other)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    try:
        computer.double_click()
        url = computer.follow()["url"]
        assert url != f"http://127.0.0.1:{computer.port}/quick"
        assert "视频翻译" in fetch(url).decode()
        computer.double_click().wait(20)  # 换过的端口记住了
        assert computer.pages()[-1] == url
    finally:
        other.shutdown()


def test_frozen_server_is_replaced(computer):
    computer.double_click()
    computer.follow()
    frozen, = computer.servers()
    os.kill(frozen, signal.SIGSTOP)
    computer.double_click()
    assert computer.follow(1)["url"] == f"http://127.0.0.1:{computer.port}/quick"
    assert not process.is_alive(frozen) and len(computer.servers()) == 1


def test_broken_program_is_explained_and_retry_works(computer):
    computer.broken.touch()
    click = computer.double_click()
    state = computer.follow()
    assert "再试一次" in state["message"] and "安装程序" in state["message"]
    assert "缺少文件" in state["details"]
    page = computer.pages()[0]
    fetch(page + "retry", "POST", {"Origin": "https://evil.example"})  # 别的网站不能触发
    assert json.loads(fetch(page + "state"))["message"]
    computer.broken.unlink()
    fetch(page + "retry", "POST", {"Origin": page.rstrip("/")})
    assert eventually(lambda: json.loads(fetch(page + "state")))["url"]
    assert click.wait(20) == 0


def test_damaged_settings_are_restored(computer):
    config_path(computer.data).write_bytes(b"\x00\x00: [")
    computer.double_click()
    assert computer.follow()["url"].endswith(f":{computer.port}/quick")


# ---- 选择存放位置 ----

@pytest.fixture
def places(monkeypatch, tmp_path):
    monkeypatch.delenv("VAT_DATA_DIR", raising=False)
    monkeypatch.setattr(launcher, "_settings_dir", lambda: tmp_path / "settings")
    folders = [tmp_path / "D" / "VAT-Data", tmp_path / "C" / "VAT-Data"]
    monkeypatch.setattr(launcher, "_candidates", lambda: folders)
    return folders


def never(_):
    raise AssertionError("不该询问")


def test_first_choice_is_remembered(places, monkeypatch):
    assert launcher.data_dir(never) == places[0]
    monkeypatch.setattr(launcher, "_candidates", lambda: places[::-1])  # 之后别的磁盘空间更大
    assert launcher.data_dir(never) == places[0]


def test_existing_data_is_found_after_system_reinstall(places):
    ensure_home_config(places[1])
    assert launcher.data_dir(never) == places[1]


def test_unwritable_disk_is_skipped(places):
    places[0].parent.write_text("这里不能建文件夹")
    assert launcher.data_dir(never) == places[1]


def test_unplugged_disk_asks_before_starting_over(places):
    assert launcher.data_dir(never) == places[0]
    places[0].rmdir()
    places[0].parent.rmdir()
    places[0].parent.write_text("磁盘不见了")
    with pytest.raises(SystemExit):
        launcher.data_dir(lambda text: False)
    asked = []
    assert launcher.data_dir(lambda text: asked.append(text) or True) == places[1]
    assert "移动硬盘" in asked[0]


def test_full_system_disk_does_not_stop_the_first_open(places, monkeypatch, tmp_path):
    """系统盘写不进去时，仍能用别的磁盘；下次按里面的设置找回同一个位置。"""
    (tmp_path / "settings").write_text("这里建不了文件夹")
    assert launcher.data_dir(never) == places[0]
    ensure_home_config(places[0])
    monkeypatch.setattr(launcher, "_candidates", lambda: places[::-1])
    assert launcher.data_dir(never) == places[0]


def test_early_failures_are_explained_in_chinese(places, monkeypatch, tmp_path):
    shown = []
    monkeypatch.setattr(launcher, "message_box", lambda text, question=False: shown.append(text) or False)

    def no_ports(*_):
        raise OSError(10013, "An attempt was made to access a socket in a way forbidden")

    monkeypatch.setattr(launcher, "ThreadingHTTPServer", no_ports)
    assert launcher.main([]) == 1
    assert "重启电脑" in shown[0] and "attempt" not in shown[0]

    monkeypatch.setattr(launcher, "open_app", lambda: 1 / 0)
    assert launcher.main([]) == 1
    assert "ZeroDivisionError" not in shown[1] and "出错详情.txt" in shown[1]
    assert "ZeroDivisionError" in (tmp_path / "settings" / "出错详情.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("quiet, answer, kept", [(False, False, True), (False, True, False), (True, None, False)])
def test_uninstall_asks_before_deleting_models(monkeypatch, tmp_path, quiet, answer, kept):
    """模型有几百 MB，重新安装时还要再下，删不删由使用者决定；视频和设置总是留下。"""
    monkeypatch.setenv("VAT_DATA_DIR", str(tmp_path))
    ensure_home_config(tmp_path)
    for name in ("models/small", "components", "work", "videos"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "file.bin").write_bytes(b"x" * 1000)
    asked = []
    monkeypatch.setattr(launcher, "message_box", lambda text, question=False: asked.append(question) or answer)
    assert launcher.before_uninstall(quiet) == 0
    assert (tmp_path / "models/small/file.bin").exists() is (tmp_path / "components/file.bin").exists() is kept
    assert (tmp_path / "videos/file.bin").exists() and config_path(tmp_path).exists() and not (tmp_path / "work").exists()
    assert asked == ([] if quiet else [True, False])


def test_installer_can_check_the_program():
    run = lambda **env: subprocess.run([sys.executable, "-m", "vat.launcher", "--check"], cwd=ROOT, timeout=60,
                                       capture_output=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", **env}).returncode
    assert run() == 0


# ---- Docker 的启动脚本 ----

@pytest.fixture
def docker(tmp_path):
    """假的 docker 命令：记下每次调用，可以让显卡检查或显卡启动失败。"""
    calls = tmp_path / "calls.txt"
    command = tmp_path / "bin" / "docker"
    command.parent.mkdir()
    command.write_text(f"""#!/bin/sh
echo "$*" >> "{calls}"
case "$*" in
*nvidia-smi*) exit "${{NO_CARD:-0}}" ;;
*compose.gpu.yml*) exit "${{GPU_START_FAILS:-0}}" ;;
esac
""")
    command.chmod(0o755)

    def start(**env):
        calls.write_text("")
        clean = {key: value for key, value in os.environ.items() if not key.startswith("VAT_")}
        result = subprocess.run(["sh", str(ROOT / "packaging" / "docker" / "start.sh")], capture_output=True, text=True,
                                env={**clean, "PATH": f"{command.parent}:{os.environ['PATH']}", **env})
        started = [line for line in calls.read_text().splitlines() if " up " in line]
        return result, started
    return start


def test_docker_uses_the_gpu_and_falls_back_to_the_processor(docker):
    result, started = docker()
    assert result.returncode == 0 and len(started) == 1 and "compose.gpu.yml" in started[0]
    assert "http://127.0.0.1:8094" in result.stdout
    for problem in ({"NO_CARD": "1"}, {"GPU_START_FAILS": "1"}):
        result, started = docker(**problem)
        assert result.returncode == 0 and "compose.gpu.yml" not in started[-1] and "用处理器运行" in result.stdout


def test_docker_is_not_opened_to_the_network_without_a_password(docker):
    result, started = docker(VAT_LISTEN="0.0.0.0")
    assert result.returncode == 1 and "访问密码" in result.stderr and not started
    result, started = docker(VAT_LISTEN="0.0.0.0", VAT_WEB_PASSWORD="x", VAT_PORT="9000")
    assert result.returncode == 0 and started and ":9000（用户名随便填" in result.stdout
