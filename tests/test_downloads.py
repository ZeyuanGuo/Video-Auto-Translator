"""下载器在真实 HTTP 服务上的行为：断线续传、换地址、校验、取消、磁盘空间、失效代理。"""

import hashlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vat.utils import downloads
from vat.utils.downloads import DownloadCancelled, DownloadError, NetworkProblem, RemoteFile, fetch, fetch_all, missing_files

CONTENT = bytes(range(256)) * 8192  # 2 MB


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        server = self.server
        server.requests.append((self.path, self.headers.get("Range")))
        if self.path == "/missing" or server.broken > 0 and self.path == "/sometimes":
            server.broken -= 1
            self.send_error(404 if self.path == "/missing" else 502)
            return
        body = CONTENT if self.path != "/tampered" else CONTENT[:-1] + b"x"
        start = 0
        if self.path.startswith("/always-breaks"):  # 不支持续传，而且每次都在中途断开
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:700_000])
            self.wfile.flush()
            self.connection.close()
            return
        if self.headers.get("Range") and self.path != "/no-range":
            start = int(self.headers["Range"].split("=")[1].rstrip("-"))
            self.send_response(200 if self.path == "/modelscope" else 206)
            if self.path == "/modelscope":  # 魔搭的小文件：内容是接着的，状态码却是 200
                self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            if self.path == "/wrong-position":
                self.send_header("Content-Range", f"bytes 0-{len(body) - 1}/{len(body)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        if self.path == "/breaks" and not start:
            self.wfile.write(body[:700_000])
            self.wfile.flush()
            self.connection.close()
            return
        if not server.pause:
            self.wfile.write(body[start:])
            return
        try:
            for position in range(start, len(body), 4096):
                self.wfile.write(body[position:position + 4096])
                time.sleep(server.pause)
        except OSError:
            pass  # 下载方换到别的地址去了


def _start():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.requests, httpd.pause, httpd.broken = [], 0, 0
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    httpd.base = f"http://127.0.0.1:{httpd.server_port}"
    return httpd


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(downloads, "_speeds", {})
    monkeypatch.setattr(downloads, "_resting", {})
    monkeypatch.setattr(downloads, "_ROUND_WAIT_SEC", 0.05)
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    httpd = _start()
    yield httpd
    httpd.shutdown()


@pytest.fixture
def other_server():
    httpd = _start()
    yield httpd
    httpd.shutdown()


def _file(server, *paths, name="model.bin"):
    return RemoteFile(name, len(CONTENT), hashlib.sha256(CONTENT).hexdigest(),
                      tuple(server.base + path for path in paths))


def test_download_continues_when_the_connection_breaks(server, tmp_path):
    fetch(_file(server, "/breaks"), tmp_path / "model.bin")
    assert (tmp_path / "model.bin").read_bytes() == CONTENT
    (_, first), (_, second) = server.requests
    assert first is None and second.startswith("bytes=")
    assert not (tmp_path / "model.bin.part").exists()


def test_partial_file_survives_a_failed_run_and_is_continued_later(server, tmp_path):
    (tmp_path / "model.bin.part").write_bytes(CONTENT[:900_000])
    with pytest.raises(DownloadError, match="网络不稳定"):
        fetch(_file(server, "/missing"), tmp_path / "model.bin")
    fetch(_file(server, "/good"), tmp_path / "model.bin")
    assert (tmp_path / "model.bin").read_bytes() == CONTENT
    assert server.requests[-1] == ("/good", "bytes=900000-")


def test_next_address_is_used_when_one_fails(server, tmp_path):
    item = _file(server, "/missing", "/tampered", "/good")
    fetch(item, tmp_path / "model.bin")
    assert (tmp_path / "model.bin").read_bytes() == CONTENT
    assert [path for path, _ in server.requests] == ["/missing", "/tampered", "/good"]


def test_address_without_resume_support_starts_over(server, tmp_path):
    (tmp_path / "model.bin.part").write_bytes(b"\0" * 1000)
    fetch(_file(server, "/no-range"), tmp_path / "model.bin")
    assert (tmp_path / "model.bin").read_bytes() == CONTENT


def test_wrong_content_never_becomes_the_final_file(server, tmp_path):
    with pytest.raises(DownloadError, match="下载网站有问题"):
        fetch(_file(server, "/tampered"), tmp_path / "model.bin")
    assert list(tmp_path.iterdir()) == []


def test_dead_proxy_left_in_the_system_does_not_matter(server, tmp_path, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    fetch(_file(server, "/good"), tmp_path / "model.bin")
    assert (tmp_path / "model.bin").exists()


def test_cancel_keeps_the_partial_file(server, tmp_path):
    seen = []
    with pytest.raises(DownloadCancelled):
        fetch(_file(server, "/good"), tmp_path / "model.bin", seen.append, lambda: len(seen) >= 2)
    assert (tmp_path / "model.bin.part").stat().st_size > 0


def test_group_progress_and_skip_finished_files(server, tmp_path):
    files = [_file(server, "/good", name="a.bin"), _file(server, "/good", name="sub/b.bin")]
    fetch(files[0], tmp_path / "a.bin")
    server.requests.clear()
    progress = []
    fetch_all(files, tmp_path, lambda done, total: progress.append((done, total)))
    assert len(server.requests) == 1
    assert progress[0][0] > len(CONTENT) and progress[-1] == (2 * len(CONTENT), 2 * len(CONTENT))
    assert missing_files(files, tmp_path) == []


def test_not_enough_disk_space_is_reported_before_downloading(server, tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "_KEEP_FREE_BYTES", 10 ** 18)
    with pytest.raises(DownloadError, match="磁盘空间不够"):
        fetch_all([_file(server, "/good")], tmp_path)
    assert server.requests == []


def _both(server, other_server, name="model.bin"):
    return RemoteFile(name, len(CONTENT), hashlib.sha256(CONTENT).hexdigest(),
                      (server.base + "/good", other_server.base + "/good"))


def test_slow_address_is_replaced_and_the_fast_one_is_remembered(server, other_server, tmp_path, monkeypatch):
    """每秒 70 多 KB 的地址也要换掉：剩下的内容按这个速度还要等很久。"""
    monkeypatch.setattr(downloads, "_WINDOW_SEC", 0.2)
    monkeypatch.setattr(downloads, "_PATIENCE_SEC", 1)
    server.pause = 0.05
    started = time.monotonic()
    fetch(_both(server, other_server), tmp_path / "a.bin")
    assert time.monotonic() - started < 5
    assert (tmp_path / "a.bin").read_bytes() == CONTENT
    assert len(server.requests) == 1
    assert other_server.requests[0][1].startswith("bytes=")  # 接着下，不从头来
    fetch(_both(server, other_server, "b.bin"), tmp_path / "b.bin")
    assert len(server.requests) == 1  # 下一个文件不再从慢的开始


def test_when_every_address_is_slow_the_fastest_is_used(server, other_server, tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "_WINDOW_SEC", 0.1)
    monkeypatch.setattr(downloads, "_PATIENCE_SEC", 0)
    server.pause, other_server.pause = 0.0015, 0.006
    fetch(_both(server, other_server), tmp_path / "model.bin")
    assert (tmp_path / "model.bin").read_bytes() == CONTENT
    assert len(server.requests) == 2 and len(other_server.requests) == 1  # 各试一次，然后回到快的那个


def test_only_address_is_never_given_up_for_being_slow(server, tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "_WINDOW_SEC", 0)
    monkeypatch.setattr(downloads, "_PATIENCE_SEC", 0)
    fetch(_file(server, "/good"), tmp_path / "model.bin")
    assert len(server.requests) == 1


def test_continuing_from_the_wrong_position_is_refused(server, tmp_path):
    (tmp_path / "model.bin.part").write_bytes(CONTENT[:900_000])
    fetch(_file(server, "/wrong-position", "/good"), tmp_path / "model.bin")
    assert (tmp_path / "model.bin").read_bytes() == CONTENT
    assert server.requests[-1] == ("/good", "bytes=900000-")  # 之前下好的部分没有丢


def test_resuming_works_when_the_site_answers_200_with_the_right_position(server, tmp_path):
    (tmp_path / "model.bin.part").write_bytes(CONTENT[:900_000])
    fetch(_file(server, "/modelscope"), tmp_path / "model.bin")
    assert (tmp_path / "model.bin").read_bytes() == CONTENT
    assert server.requests == [("/modelscope", "bytes=900000-")]


def test_short_outage_is_waited_out(server, tmp_path):
    server.broken = 3
    said = []
    fetch(_file(server, "/sometimes"), tmp_path / "model.bin", notify=said.append)
    assert (tmp_path / "model.bin").read_bytes() == CONTENT
    assert len(server.requests) == 4 and "正在重新连接" in said[0]


def test_long_outage_is_reported_as_a_network_problem(server, tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "_GIVE_UP_SEC", 0.3)
    server.broken = 10 ** 6
    with pytest.raises(NetworkProblem, match="网络不稳定"):
        fetch(_file(server, "/sometimes"), tmp_path / "a.bin")
    server.shutdown()
    server.server_close()
    with pytest.raises(NetworkProblem, match="连不上网络"):
        fetch(_file(server, "/good"), tmp_path / "b.bin")


def test_site_that_always_breaks_is_given_up_even_if_every_try_takes_long(server, tmp_path, monkeypatch):
    """每次都下很久才断开时，先出错的地址已经休息完了，也要算试过一轮。"""
    monkeypatch.setattr(downloads, "_REST_SEC", 0)
    monkeypatch.setattr(downloads, "_GIVE_UP_SEC", 0.3)
    with pytest.raises(NetworkProblem):
        fetch(_file(server, "/always-breaks", "/always-breaks?2"), tmp_path / "model.bin")


def test_waiting_for_the_network_can_be_cancelled(server, tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "_ROUND_WAIT_SEC", 30)
    server.broken = 10 ** 6
    said = []
    started = time.monotonic()
    with pytest.raises(DownloadCancelled):
        fetch(_file(server, "/sometimes"), tmp_path / "model.bin", cancelled=lambda: bool(said), notify=said.append)
    assert time.monotonic() - started < 5


def test_address_that_failed_once_is_tried_again_later(server, other_server, tmp_path, monkeypatch):
    """第一个网站出过一次错，后面的大文件改用很慢的第二个；过一会儿要换回来。"""
    monkeypatch.setattr(downloads, "_WINDOW_SEC", 0.2)
    monkeypatch.setattr(downloads, "_REST_SEC", 0.5)
    monkeypatch.setattr(downloads, "_PATIENCE_SEC", 1)
    first = downloads._Route(server.base + "/good", False)
    first.rest(whole_host=True)
    other_server.pause = 0.05
    started = time.monotonic()
    fetch(_both(server, other_server), tmp_path / "model.bin")
    assert time.monotonic() - started < 5
    assert (tmp_path / "model.bin").read_bytes() == CONTENT
    assert len(other_server.requests) == 1 and server.requests[0][1].startswith("bytes=")


def test_one_bad_file_does_not_put_the_whole_site_aside(server):
    bad, good = (downloads._Route(server.base + path, False) for path in ("/bad", "/good"))
    bad.rest(whole_host=False)
    assert bad.resting and not good.resting
    bad.rest(whole_host=True)
    assert good.resting
    good.works()
    assert not good.resting and bad.resting
