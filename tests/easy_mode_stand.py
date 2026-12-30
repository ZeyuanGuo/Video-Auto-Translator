"""家用版点击测试用的替身：下载源、翻译服务，以及一个隔离的家用实例。

识别模型和压制用真的；下载地址和翻译服务换成本机的替身，这样可以注入断网、密钥错误、
余额不足等情况。
"""

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOOD_KEY = "good-key-1234567890"


class FakeInternet:
    """一个进程内的 HTTP 服务，同时扮演模型下载源和翻译服务。"""

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.download_broken = False  # 下载到一半断开，且之后都连不上
        self.download_delay = 0.0  # 每 1 MB 停顿多久，用来看清进度条
        self.balance_empty = False
        self.requests = []
        self.translated_lines = 0
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()

    def _handler(internet):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, data):
                body = json.dumps(data, ensure_ascii=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                internet.requests.append(("GET", self.path))
                if self.path.startswith("/models/"):
                    return self.send_model()
                if self.path == "/v1/models" and self.authorized():
                    self.reply(200, {"data": [{"id": "glm-9-pro"}, {"id": "glm-4.7-flash"}]})

            def send_model(self):
                path = internet.models_dir / Path(self.path).relative_to("/models")
                size = path.stat().st_size
                start = int((self.headers.get("Range") or "bytes=0-").split("=")[1].rstrip("-"))
                if internet.download_broken and (size < 10_000_000 or start):
                    self.connection.close()
                    return
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(size - start))
                if start:
                    self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
                self.end_headers()
                with open(path, "rb") as stream:
                    stream.seek(start)
                    while block := stream.read(1024 * 1024):
                        self.wfile.write(block)
                        time.sleep(internet.download_delay)
                        if internet.download_broken and stream.tell() > size // 3:
                            self.wfile.flush()
                            self.connection.close()
                            return

            def authorized(self):
                if self.headers.get("Authorization") != f"Bearer {GOOD_KEY}":
                    self.reply(401, {"error": {"code": "401", "message": "令牌已过期或验证不正确"}})
                    return False
                return True

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                internet.requests.append(("POST", self.path))
                if not self.authorized():
                    return
                if internet.balance_empty:
                    return self.reply(429, {"error": {"code": "1113", "message": "余额不足或无可用资源包,请充值。"}})
                self.reply(200, {
                    "id": "1", "object": "chat.completion", "created": 1, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": internet.answer(body["messages"])}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                })
        return Handler

    def answer(self, messages):
        text = messages[-1]["content"]
        if "<br>" in text and "separate the following sentence" in text:
            sentence = text.split("\n", 1)[1]
            return "<br>".join(re.findall(r".{1,12}", sentence, re.DOTALL))
        found = re.search(r"\{.*\}", text, re.DOTALL)
        if found:
            lines = json.loads(found.group(0))
            self.translated_lines += len(lines)
            return json.dumps({key: f"这是第{key}句的中文翻译" for key in lines}, ensure_ascii=False)
        return "早上好。"


# 在启动网页服务之前，把下载地址和第一家翻译服务换成替身
_BOOTSTRAP = """
import dataclasses, sys
from vat.services import components, environment, translation_service as service
base, config, port = sys.argv[1:4]
official = components.model_files
def model_files(name):
    return [dataclasses.replace(item, urls=(f"{base}/models/{name}/{item.name}",) * 2) for item in official(name)]
components.model_files = environment.model_files = model_files
service.PROVIDERS = (dataclasses.replace(service.PROVIDERS[0], base_url=base + "/v1"),) + service.PROVIDERS[1:]
from vat.web.app import run_server
run_server(config_path=config, port=int(port))
"""


class Home:
    """一台“新电脑”：独立的数据目录、用户目录和端口。"""

    def __init__(self, directory: Path, internet: FakeInternet, use_gpu: bool = False):
        self.data = Path(directory) / "视频翻译 数据"
        self.home = Path(directory) / "小明"
        self.internet = internet
        self.use_gpu = use_gpu
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.process = None
        self.home.mkdir(parents=True, exist_ok=True)

    @property
    def config(self) -> Path:
        return self.data / "config.yaml"

    def start(self) -> None:
        from vat.services.home_config import ensure_home_config
        self.settings_state = ensure_home_config(self.data)
        env = {key: value for key, value in os.environ.items() if "proxy" not in key.lower()}
        temporary = self.data / "temp"
        temporary.mkdir(exist_ok=True)
        env.update(HOME=str(self.home), TMPDIR=str(temporary), PYTHONPATH=str(ROOT), PYTHONUTF8="1",
                   VAT_USER_DIR=str(self.data), no_proxy="*")
        if not self.use_gpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        self.log = open(self.data / "web.log", "a", encoding="utf-8")
        self.process = subprocess.Popen(
            [sys.executable, "-c", _BOOTSTRAP, self.internet.url, str(self.config), str(self.port)],
            cwd=ROOT, env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                if self.get("/api/setup/ping")["app"] == "vat":
                    return
            except OSError:
                time.sleep(0.2)
        raise AssertionError("网页服务没有启动:\n" + (self.data / "web.log").read_text(encoding="utf-8")[-3000:])

    def get(self, path: str):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return json.load(opener.open(self.url + path, timeout=20))

    def kill(self) -> None:
        """像断电一样直接结束：网页服务和正在处理的任务都不留清理机会。"""
        for pid in self._processes():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if self.process:
            self.process.wait(10)
        self.log.close()

    def _processes(self):
        marker = str(self.config).encode()
        for entry in Path("/proc").iterdir():
            if entry.name.isdigit():
                try:
                    if marker in (entry / "cmdline").read_bytes():
                        yield int(entry.name)
                except OSError:
                    continue


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]
