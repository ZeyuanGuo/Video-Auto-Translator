"""Throttled transport progress without inventing a live completion percent."""

import threading
import time
from urllib.parse import urlsplit, urlunsplit

from vat.utils.logger import setup_logger

logger = setup_logger("downloader.progress")


class DownloadProgressLogger:
    """Report per-stream bytes/fragments every 30 seconds and on completion."""

    def __init__(self, video_id: str, proxy: str, *, live: bool = False):
        self.video_id = video_id
        self.live = live
        if "://" in proxy:
            parsed = urlsplit(proxy)
            proxy = urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
        self.proxy = proxy
        self._last_report = {}
        self._lock = threading.Lock()

    def __call__(self, progress: dict) -> None:
        status = progress.get("status")
        if status not in {"downloading", "finished"}:
            return
        info = progress.get("info_dict") or {}
        stream = str(info.get("format_id") or progress.get("filename") or "media")
        now = time.monotonic()
        with self._lock:
            previous = self._last_report.get(stream)
            if status != "finished" and previous is not None and now - previous < 30:
                return
            self._last_report[stream] = now
        downloaded = int(progress.get("downloaded_bytes") or 0)
        fragment = progress.get("fragment_index")
        fragments = progress.get("fragment_count")
        fragment_text = f"{fragment}/{fragments or '?'}" if fragment is not None else "-"
        speed = progress.get("speed")
        speed_text = f"{speed / 1048576:.2f} MiB/s" if speed is not None else "-"
        state = "流接收完成，待校验" if status == "finished" else "实时录制" if self.live else "下载中"
        logger.info(
            "[LIVE_DOWNLOAD] video=%s | 状态=%s | 网络=%s | 流=%s | 已接收=%.1f MiB | 分片=%s | 速率=%s | 文件=%s",
            self.video_id, state, self.proxy, stream, downloaded / 1048576,
            fragment_text, speed_text, progress.get("filename") or "-",
        )
