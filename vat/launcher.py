"""桌面图标的入口：准备设置、启动网页服务、打开浏览器。

    pythonw -m vat.launcher          打开（已经在运行时只打开网页）
    pythonw -m vat.launcher --stop   关闭，安装和卸载程序在替换文件前调用
    pythonw -m vat.launcher --uninstall [--quiet]  卸载前删除可以重新下载的文件，保留视频和设置
    pythonw -m vat.launcher --check  检查程序文件能不能用，安装程序换掉旧版之前调用
    python  -m vat.launcher --serve  在前台运行，不打开浏览器，供 Docker 使用

使用者看不到命令行，所以每一种失败都要在网页或弹窗里用中文说明，并给出能点的下一步。
双击后先用标准库显示“正在打开”，再加载程序本身：慢电脑上第一次加载要十几秒，不能没有反应。
"""

import json
import os
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Iterator, List, Optional

WINDOWS = sys.platform == "win32"
PROGRAM_DIR = Path(__file__).resolve().parent.parent
APP_NAME = "视频翻译"
DATA_DIR_NAME = "VAT-Data"  # 用英文：部分视频和识别组件不支持中文路径
START_TIMEOUT = 180  # 杀毒软件第一次会逐个检查程序文件，启动可能很慢
REINSTALL = "请重新运行一次安装程序，它会修复程序，视频和设置都会保留。"

# 直接连接本机，不经过系统里可能残留的代理
_local = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class LaunchError(Exception):
    """能向使用者说明的失败。"""


# ---- 数据放在哪里 ----

def _settings_dir() -> Path:
    if WINDOWS:
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "VAT"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "vat"


def _drives_by_free_space() -> List[Path]:
    """本机固定磁盘的根目录，剩余空间多的在前。"""
    import ctypes
    import shutil
    kernel = ctypes.windll.kernel32
    mask, drives = kernel.GetLogicalDrives(), []
    for index in range(26):
        root = f"{chr(65 + index)}:\\"
        if mask >> index & 1 and kernel.GetDriveTypeW(ctypes.c_wchar_p(root)) == 3:  # 3 = 固定磁盘
            try:
                drives.append((shutil.disk_usage(root).free, Path(root)))
            except OSError:
                pass
    return [root for _, root in sorted(drives, key=lambda item: -item[0])]


def _candidates() -> List[Path]:
    if not WINDOWS:
        return [_settings_dir() / DATA_DIR_NAME]
    places = [root / DATA_DIR_NAME for root in _drives_by_free_space()]
    public = os.environ.get("PUBLIC")  # 普通用户不能在磁盘根目录建文件夹时使用
    return places + ([Path(public) / DATA_DIR_NAME] if public else []) + [_settings_dir() / DATA_DIR_NAME]


def _writable(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder) as probe:  # 名字不重复，连续双击时互不影响
            probe.write(b"1")
        return True
    except OSError:
        return False


def remembered_data_dir() -> Optional[Path]:
    if os.environ.get("VAT_DATA_DIR"):
        return Path(os.environ["VAT_DATA_DIR"])
    try:
        text = (_settings_dir() / "location.txt").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return Path(text) if text else None


def data_dir(ask: Callable[[str], bool]) -> Path:
    """视频、模型和设置所在的文件夹。第一次选剩余空间最大的磁盘，之后一直用同一个。"""
    remembered = remembered_data_dir()
    if remembered:
        if _writable(remembered):
            return remembered
        if os.environ.get("VAT_DATA_DIR"):
            raise LaunchError("存放视频的文件夹无法写入，请检查它的权限和磁盘空间。")
        if not ask(f"存放视频的磁盘（{remembered.anchor or remembered}）打不开。\n\n"
                   "如果它是移动硬盘，请插好后点“否”，再重新打开。\n"
                   "如果以后不用这个磁盘了，点“是”，换一个磁盘重新开始。"):
            raise SystemExit(0)
    places = [place for place in _candidates() if place != remembered]
    # 重装系统后，其它磁盘上原来的视频和设置还在，接着用
    places.sort(key=lambda place: not (place / "config.yaml").exists())
    for place in places:
        if _writable(place):
            _remember(place)
            return place
    raise LaunchError("电脑上没有可以存放视频的位置，请清理磁盘空间后再打开。")


def _remember(place: Path) -> None:
    """记下选好的位置。系统盘满了写不进去也能继续：下次会按里面已有的设置文件找回同一个位置。"""
    record = _settings_dir() / "location.txt"
    try:
        record.parent.mkdir(parents=True, exist_ok=True)
        temporary = record.with_name("location.new")
        temporary.write_text(str(place), encoding="utf-8")
        os.replace(temporary, record)
    except OSError:
        pass


# ---- 已经在运行的服务 ----

def _record_path(data: Path) -> Path:
    return data / "server.json"


def _read_record(data: Path) -> dict:
    try:
        return json.loads(_record_path(data).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _is_ours(port: int, data: Path, timeout: float = 5) -> bool:
    """占着这个端口的是不是正在使用同一份数据的本程序。"""
    try:
        with _local.open(f"http://127.0.0.1:{port}/api/setup/ping", timeout=timeout) as response:
            answer = json.loads(response.read(4096))
        return answer.get("app") == "vat" and Path(answer.get("data_dir", "")) == data.absolute()
    except (OSError, ValueError, AttributeError):
        return False


def running_port(data: Path) -> Optional[int]:
    port = _read_record(data).get("port")
    return port if port and _is_ours(port, data) else None


def _stop_unresponsive(data: Path) -> None:
    """上次的服务还在但不再回应时结束它。正在处理的视频是独立进程，不受影响。"""
    from vat.utils import process
    record = _read_record(data)
    pid = record.get("pid")
    if not pid or process.identity(pid) != record.get("identity"):
        return
    if any(_is_ours(record["port"], data, timeout=8) for _ in range(3)):
        return
    process.terminate_one(pid)


def _free_port(preferred: int) -> int:
    import socket
    for port in [*range(preferred, preferred + 20), 0]:
        with socket.socket() as probe:
            if not WINDOWS:  # Windows 上这个选项会允许抢占别人正在用的端口
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
                return probe.getsockname()[1]
            except OSError:
                continue
    raise LaunchError("电脑的网络组件异常，请重启电脑后再打开。")


# ---- 启动服务 ----

def _environment(data: Path) -> dict:
    temporary = data / "tmp"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", VAT_USER_DIR=str(data),
               TMP=str(temporary), TEMP=str(temporary), TMPDIR=str(temporary))
    ffmpeg = PROGRAM_DIR.parent / "ffmpeg"
    if ffmpeg.is_dir():
        env["PATH"] = f"{ffmpeg}{os.pathsep}{env.get('PATH', '')}"
    return env


def _clear_temporary(data: Path) -> None:
    """清掉上次异常退出留下的临时文件；还在使用的文件在 Windows 上删不掉，会自动跳过。"""
    import shutil
    folder = data / "tmp"
    folder.mkdir(parents=True, exist_ok=True)
    for item in folder.iterdir():
        try:
            if time.time() - item.stat().st_mtime > 86400:
                shutil.rmtree(item, ignore_errors=True) if item.is_dir() else item.unlink()
        except OSError:
            pass


def _python() -> str:
    """启动服务用的解释器：pythonw 没有输出，子进程要用 python 才能留下日志。"""
    current = Path(sys.executable)
    console = current.with_name("python.exe")
    return str(console) if current.name.lower() == "pythonw.exe" and console.exists() else str(current)


def prepare(data: Path) -> Path:
    """准备好设置文件和端口，返回设置文件的位置。"""
    from vat.config import load_config
    from vat.services.home_config import (
        config_path, ensure_home_config, ensure_home_database, update_settings,
    )
    ensure_home_config(data)
    ensure_home_database(data)
    config = config_path(data)
    preferred = load_config(str(config)).web.port
    port = _free_port(preferred)
    if port != preferred:
        update_settings(config, {"web.port": port})
    _clear_temporary(data)
    return config


def start_server(data: Path) -> int:
    """启动网页服务并等它能回应，返回端口。"""
    from vat.config import load_config
    from vat.utils import process
    _stop_unresponsive(data)
    config = prepare(data)
    port = load_config(str(config)).web.port

    log = data / "logs" / "server.log"
    log.parent.mkdir(exist_ok=True)
    if log.exists():
        try:
            os.replace(log, log.with_name("server-上次.log"))
        except OSError:
            pass
    with open(log, "ab") as output:
        server = process.spawn_background(
            [_python(), "-m", "vat", "--config", str(config), "web"],
            stdout=output, env=_environment(data), cwd=str(PROGRAM_DIR))
    _record_path(data).write_text(json.dumps(
        {"pid": server.pid, "identity": process.identity(server.pid), "port": port}), encoding="utf-8")

    deadline = time.monotonic() + START_TIMEOUT
    while time.monotonic() < deadline:
        if _is_ours(port, data):
            return port
        if server.poll() is not None:
            break
        time.sleep(0.3)
    else:
        process.terminate_one(server.pid)
    raise LaunchError("程序没有启动成功。可以先点“再试一次”；还是不行，" + REINSTALL)


@contextmanager
def _only_one(data: Path) -> Iterator[None]:
    """连续双击图标时排队，后来的等前一个启动完，直接打开网页。"""
    from filelock import FileLock
    with FileLock(str(data / "launcher.lock"), timeout=START_TIMEOUT + 30):
        yield


def _log_tail(data: Optional[Path]) -> str:
    try:
        return (data / "logs" / "server.log").read_text(encoding="utf-8", errors="replace")[-6000:]
    except (OSError, TypeError):
        return ""


# ---- “正在打开”页面 ----

_PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="renderer" content="webkit">
<title>视频翻译</title><style>
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#f5f6f8;
color:#1f2329;font:16px/1.7 system-ui,"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif}
main{max-width:480px;padding:40px;background:#fff;border-radius:14px;box-shadow:0 2px 16px #0001;text-align:center}
h1{font-size:22px;margin:0 0 10px}p{margin:8px 0;color:#4e5969}
.spin{width:36px;height:36px;margin:0 auto 18px;border:4px solid #dbe4ff;border-top-color:#3370ff;border-radius:50%;
animation:r 1s linear infinite}@keyframes r{to{transform:rotate(360deg)}}
button{margin:14px 6px 0;padding:10px 22px;border:0;border-radius:8px;background:#3370ff;color:#fff;font:inherit;cursor:pointer}
button.plain{background:#eef1f6;color:#1f2329}[hidden]{display:none!important}
</style></head><body><main>
<div class="spin" id="spin"></div><h1 id="title">正在打开“视频翻译”</h1>
<p id="text">第一次打开需要多等一会儿，好了会自动进入。</p>
<div id="actions" hidden><button id="retry">再试一次</button><button class="plain" id="copy">复制问题详情</button>
<p id="hint">需要别人帮忙时，把复制的内容发给对方。</p></div></main><script>
const $ = id => document.getElementById(id); let details = "", missed = 0;
function show(title, text, failed) { $("title").textContent = title; $("text").textContent = text;
  $("spin").hidden = failed; $("actions").hidden = !failed; }
async function check() {
  let state;
  try { state = await (await fetch("/state")).json(); missed = 0; } catch (e) {
    if (++missed > 5) { show("没有打开成功", "请关掉这个网页，再双击一次桌面上的“视频翻译”图标。", true);
      $("actions").hidden = true; return; } }
  if (state && state.url) { location.replace(state.url); return; }
  if (state && state.message) { details = state.details; show("没有打开成功", state.message, true); return; }
  setTimeout(check, 500);
}
$("retry").onclick = async () => { show("正在打开“视频翻译”", "正在重新启动，好了会自动进入。", false);
  try { await fetch("/retry", {method: "POST"}); } catch (e) {} check(); };
$("copy").onclick = async () => { try { await navigator.clipboard.writeText(details); $("copy").textContent = "已复制"; }
  catch (e) { $("copy").textContent = "没有复制成功"; } };
check();
</script></body></html>"""


class StartingScreen:
    """启动期间显示的网页。由启动器自己提供，所以服务没起来时也能说明情况。"""

    def __init__(self):
        self.state: dict = {}
        self._arrived = threading.Event()
        self._retry = threading.Event()
        screen = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, body: str, kind: str):
                content = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", f"{kind}; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self):
                if self.path != "/state":
                    return self._reply(_PAGE, "text/html")
                state = screen.state
                self._reply(json.dumps(state), "application/json")
                if "url" in state:
                    screen._arrived.set()

            def do_POST(self):
                if self.path == "/retry" and self.headers.get("Origin") == screen.url.rstrip("/"):
                    screen.state = {}
                    screen._retry.set()
                self._reply("{}", "application/json")

            def log_message(self, *_):
                pass

        try:
            self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        except OSError as exc:
            raise LaunchError("电脑的网络组件异常，程序打不开。请重启电脑后再试。") from exc
        self.url = f"http://127.0.0.1:{self._server.server_port}/"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def go_to(self, url: str) -> None:
        self.state = {"url": url}
        if not self._arrived.wait(15):
            open_browser(url)  # 网页被关掉了，重新打开一个

    def wait_retry(self, message: str, details: str) -> bool:
        """显示失败原因，等使用者点“再试一次”。十分钟没有动作就退出。"""
        self._retry.clear()
        self.state = {"message": message, "details": details}
        return self._retry.wait(600)

    def close(self) -> None:
        self._server.shutdown()


# ---- 与使用者的交互 ----

def message_box(text: str, question: bool = False) -> bool:
    if not WINDOWS:
        print(text, file=sys.stderr)
        return False
    import ctypes
    style = 0x4 | 0x30 if question else 0x40  # 是/否 + 警告图标，或只有确定
    return ctypes.windll.user32.MessageBoxW(None, text, APP_NAME, style | 0x10000) == 6


def open_browser(url: str) -> None:
    try:
        if webbrowser.open(url):
            return
    except Exception:
        pass
    message_box(f"请打开浏览器，在地址栏输入下面的地址：\n\n{url}")


def open_app() -> int:
    data = data_dir(lambda text: message_box(text, question=True))
    port = running_port(data)
    if port:
        open_browser(f"http://127.0.0.1:{port}/quick")
        return 0
    screen = StartingScreen()
    open_browser(screen.url)
    try:
        while True:
            try:
                with _only_one(data):
                    port = running_port(data) or start_server(data)
                screen.go_to(f"http://127.0.0.1:{port}/quick")
                return 0
            except LaunchError as exc:
                message, details = str(exc), _log_tail(data)
            except OSError as exc:
                message = "磁盘已满，请清理出一些空间后再试。" if getattr(exc, "errno", 0) == 28 \
                    else "存放视频的文件夹无法写入，请检查磁盘是否已满或被杀毒软件拦截。"
                details = _describe(exc)
            except Exception as exc:  # 缺文件、文件损坏时可能在任何一处出错
                message, details = "程序文件不完整。" + REINSTALL, _describe(exc)
            if not screen.wait_retry(message, details):
                return 1
    finally:
        screen.close()


def _describe(exc: BaseException) -> str:
    import traceback
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-6000:]


def stop_app() -> int:
    """关闭服务和正在处理的视频；没做完的下次可以继续。"""
    data = remembered_data_dir()
    port = running_port(data) if data else None
    if port:
        try:
            _local.open(urllib.request.Request(
                f"http://127.0.0.1:{port}/api/setup/quit?force=true", method="POST"), timeout=30).close()
        except OSError:
            pass
    from vat.utils import process
    pid = _read_record(data).get("pid") if data else None
    deadline = time.monotonic() + 15
    while port and pid and process.is_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.2)
    if WINDOWS:
        process.terminate_program(Path(sys.executable).parent.parent)
    return 0


def before_uninstall(quiet: bool) -> int:
    """删除临时文件，模型和显卡组件由使用者决定；视频、设置和处理记录留下，并告诉使用者在哪。"""
    import shutil
    data = remembered_data_dir()
    if data and (data / "config.yaml").exists():
        downloaded = [data / name for name in ("models", "components")]
        size = sum(item.stat().st_size for folder in downloaded for item in folder.rglob("*") if item.is_file())
        if size and not quiet and not message_box(
                f"要把下载好的识别模型也删掉吗？占用 {size / 1e9:.1f} GB。\n\n"
                "以后还打算安装的话，请点“否”，到时候不用重新下载。", question=True):
            downloaded = []
        for folder in [*downloaded, *(data / name for name in ("cache", "work", "tmp"))]:
            shutil.rmtree(folder, ignore_errors=True)
        if not quiet:
            message_box(f"您的视频和设置保留在这个文件夹里：\n\n{data}\n\n以后重新安装可以接着用；不需要的话，直接删掉这个文件夹就行。")
    return 0


def serve() -> int:
    """在前台运行服务，由外部（例如 Docker）负责重启和停止。"""
    data = data_dir(lambda text: False)
    from vat.services.home_config import (
        config_path, ensure_home_config, ensure_home_database, update_settings,
    )
    ensure_home_config(data)
    ensure_home_database(data)
    host, port = os.environ.get("VAT_HOST", "0.0.0.0"), int(os.environ.get("VAT_PORT", "8094"))
    update_settings(config_path(data), {"web.host": host, "web.port": port})
    _clear_temporary(data)
    command = [_python(), "-m", "vat", "--config", str(config_path(data)), "web"]
    os.chdir(PROGRAM_DIR)
    os.execve(command[0], command, _environment(data))


def check_program() -> int:
    """把平时要用的组件都加载一遍，缺文件时会报错，由 main 返回失败。"""
    import vat.pipeline.executor  # noqa: F401
    import vat.web.app  # noqa: F401
    import ctranslate2  # noqa: F401
    import faster_whisper  # noqa: F401
    return 0


def _save_details(exc: BaseException) -> str:
    """弹窗里不放看不懂的报错，写进文件，需要别人帮忙时发给对方。"""
    try:
        record = _settings_dir() / "出错详情.txt"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(_describe(exc), encoding="utf-8")
        return f"\n\n需要别人帮忙时，把这个文件发给对方：\n{record}"
    except OSError:
        return ""


def main(argv: Optional[List[str]] = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    try:
        if "--check" in arguments:
            try:
                return check_program()
            except Exception as exc:
                _save_details(exc)
                return 1
        if "--stop" in arguments:
            return stop_app()
        if "--uninstall" in arguments:
            return before_uninstall("--quiet" in arguments)
        if "--serve" in arguments:
            return serve()
        return open_app()
    except LaunchError as exc:
        message_box(str(exc))
    except Exception as exc:
        message_box(f"程序没有打开成功。{REINSTALL}{_save_details(exc)}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
