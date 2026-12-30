"""下载大文件：多个下载地址、断点续传、校验。

用于下载识别模型和显卡组件。使用者的网络情况未知：可能直连国外网站不通，也可能系统里
残留着已经失效的代理设置。因此每个地址都有直连和按系统代理两条线路，出错就换下一条，
过一会儿再回头试出错的那条；全都不通时等一等再从头试，几分钟都没有进展才算失败。
预计要等很久时，把其余线路各试几秒，再回到最快的那一条。后面的文件直接从已知最快的线路
开始。已经下好的部分留在 .part 文件里，换线路和下次重试都接着下。只有校验通过的文件才会
改成正式名字，所以正式文件存在就代表完整。
"""

import hashlib
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import httpx

from .logger import setup_logger

logger = setup_logger("downloads")

_WINDOW_SEC = 8  # 每隔这么久算一次速度
_PATIENCE_SEC = 300  # 按现在的速度还要等更久，就看看别的线路是不是更快
_WORTH_SWITCHING = 1.5  # 别的线路要快这么多倍才值得换，免得来回切换
_GIVE_UP_SEC = 180  # 所有线路都不通、这么久没有任何进展，才算下载失败
_ROUND_WAIT_SEC = 5  # 所有线路都不通时，第一次等这么久再试，之后每次加倍，最多半分钟
_REST_SEC, _MAX_REST_SEC = 60, 600  # 出错的线路先往后排这么久，连续出错时加倍
_speeds: Dict[Tuple[str, bool], float] = {}  # （网站, 是否经系统代理）→ 最近测到的每秒字节数
# 出错的线路 → （连续出错次数, 什么时候可以再试）。连不上时按网站记，返回错误或内容不对时只记那一个地址
_resting: Dict[Tuple[str, bool], Tuple[int, float]] = {}
_KEEP_FREE_BYTES = 500 * 1024 * 1024


class DownloadError(RuntimeError):
    """下载没有成功。消息可以直接展示给使用者。"""


class DownloadCancelled(DownloadError):
    pass


class NotEnoughSpace(DownloadError):
    pass


class NetworkProblem(DownloadError):
    """网络或下载网站的问题，过一会儿再试可能就好。"""


@dataclass(frozen=True)
class RemoteFile:
    name: str  # 相对目标目录的文件名
    size: int
    sha256: str
    urls: Tuple[str, ...]


def missing_files(files: Sequence[RemoteFile], directory: Path) -> List[RemoteFile]:
    """返回还没有下载完整的文件。"""
    return [item for item in files if _size(directory / item.name) != item.size]


def damaged_files(files: Sequence[RemoteFile], directory: Path) -> List[Path]:
    """返回已经存在但内容与校验值不符的文件。"""
    existing = [(directory / item.name, item.sha256) for item in files if (directory / item.name).exists()]
    return [path for path, sha256 in existing if file_sha256(path) != sha256]


def fetch_all(
    files: Sequence[RemoteFile],
    directory: Path,
    progress: Callable[[int, int], None] = lambda done, total: None,
    cancelled: Callable[[], bool] = lambda: False,
    notify: Callable[[str], None] = lambda text: None,
) -> None:
    """把一组文件下载到 directory，progress 收到的是这组文件合计的已完成与总字节数。

    notify 收到的是可以直接显示给使用者的临时情况，例如正在重新连接。
    """
    directory.mkdir(parents=True, exist_ok=True)
    total = sum(item.size for item in files)
    pending = missing_files(files, directory)
    remaining = sum(item.size - min(item.size, _size(_part(directory / item.name))) for item in pending)
    free = shutil.disk_usage(directory).free
    if pending and free < remaining + _KEEP_FREE_BYTES:
        raise NotEnoughSpace(
            f"磁盘空间不够：还需要 {_gb(remaining + _KEEP_FREE_BYTES)}，"
            f"{directory.anchor or '所在磁盘'} 只剩 {_gb(free)}。请清理一些文件后重试。"
        )
    done = total - sum(item.size for item in pending)
    for item in pending:
        base = done
        fetch(item, directory / item.name, lambda got: progress(base + got, total), cancelled, notify)
        done += item.size
    progress(total, total)


def fetch(
    item: RemoteFile,
    target: Path,
    progress: Callable[[int], None] = lambda done: None,
    cancelled: Callable[[], bool] = lambda: False,
    notify: Callable[[str], None] = lambda text: None,
) -> None:
    """下载一个文件。所有地址都失败时抛出 DownloadError。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = _part(target)
    problems: List[str] = []
    rounds, moved, reached = 0, time.monotonic(), _size(part)  # 最近一次有进展的时间，和那时的大小
    routes = [_Route(url, use_system_proxy) for url in item.urls for use_system_proxy in _proxy_choices()]
    failed = set()  # 这一轮里出过错的线路
    while routes:
        remaining = item.size - _size(part)
        if _size(part) > reached:
            rounds, moved, reached = 0, time.monotonic(), _size(part)
            problems.clear()
        if all(one in failed or one.resting for one in routes):  # 刚刚每条都试过，都不通
            if time.monotonic() - moved > _GIVE_UP_SEC:
                break
            notify("网络不稳定，正在重新连接。已下载的部分会保留")
            _wait(min(_ROUND_WAIT_SEC * 2 ** rounds, 30), cancelled)
            rounds += 1
            failed.clear()
            for one in routes:
                one.wake()
        # 这一轮出过错的先不用；同样好时按原来的顺序
        route = min(routes, key=lambda one: (one in failed, one.rank(remaining)))
        others = [one for one in routes if one is not route]
        try:
            _download(route, part, item.size, others, progress, cancelled)
            if file_sha256(part) == item.sha256:
                os.replace(part, target)
                logger.info("已下载 %s（%s）", item.name, route.host)
                return
            part.unlink(missing_ok=True)
            problems.append(f"{route.host} 的文件内容不对")
            routes = [one for one in others if one.url != route.url]  # 换条线路拿到的还是同一个文件
        except DownloadCancelled:
            raise
        except _TooSlow:
            logger.info("%s 每秒只有 %.0f KB，试试别的下载地址", route.host, route.speed / 1024)
        except (httpx.HTTPError, ValueError) as exc:
            problems.append(f"{route.host} {_reason(exc)}")
            logger.info("从 %s 下载 %s 失败: %s: %s", route.host, item.name, type(exc).__name__, exc)
            failed.add(route)
            route.rest(whole_host=isinstance(exc, httpx.TransportError))
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403, 404, 410):
                routes = others  # 这个地址没有这个文件，再试也一样
        except OSError as exc:
            logger.warning("写入 %s 失败: %s", part, exc)
            raise DownloadError("文件写不进去，可能是磁盘满了，或者被杀毒软件拦住了。请检查一下，然后点“重试”。") from exc
    logger.warning("%s 没有下载成功: %s", item.name, "；".join(dict.fromkeys(problems)))
    offline = all(problem.endswith((_UNREACHABLE, _TIMED_OUT)) for problem in problems)
    raise NetworkProblem(
        "下载中断了，连不上网络。请检查电脑能不能正常上网。" if offline
        else "下载没有成功，可能是网络不稳定，也可能是下载网站有问题。"
    )


def _wait(seconds: float, cancelled: Callable[[], bool]) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if cancelled():
            raise DownloadCancelled("下载已取消")
        time.sleep(min(0.2, seconds))


class _TooSlow(Exception):
    pass


@dataclass(eq=False)
class _Route:
    """一个下载地址加上走不走系统代理。测到的速度和出错的情况，下一个文件接着用。"""
    url: str
    use_system_proxy: bool

    @property
    def host(self) -> str:
        return httpx.URL(self.url).host

    @property
    def _key(self) -> Tuple[str, bool]:
        address = httpx.URL(self.url)
        return f"{address.host}:{address.port or ''}", self.use_system_proxy

    @property
    def speed(self) -> float:
        """每秒字节数；还没有测过时为 -1。"""
        return _speeds.get(self._key, -1)

    @speed.setter
    def speed(self, value: float) -> None:
        _speeds[self._key] = value

    @property
    def _records(self) -> Tuple[Tuple[str, bool], ...]:
        return self._key, (self.url, self.use_system_proxy)

    @property
    def resting(self) -> bool:
        """刚出过错，先用别的。"""
        return any(time.monotonic() < _resting[key][1] for key in self._records if key in _resting)

    def rest(self, whole_host: bool) -> None:
        key = self._records[0 if whole_host else 1]
        times = _resting.get(key, (0, 0))[0]
        _resting[key] = times + 1, time.monotonic() + min(_REST_SEC * 2 ** times, _MAX_REST_SEC)

    def wake(self) -> None:
        """可以再试了。连续出错的次数留着，真的下到内容才清零。"""
        _resting.update({key: (_resting[key][0], 0) for key in self._records if key in _resting})

    def works(self) -> None:
        for key in self._records:
            _resting.pop(key, None)

    def rank(self, remaining: int) -> Tuple[int, float]:
        """数值越小越先用：已知够快的，没有测过的，已知较慢的，最后是刚出过错的。"""
        if self.resting:
            return 3, 0
        if self.speed < 0:
            return 1, 0
        return (0 if self.speed * _PATIENCE_SEC >= remaining else 2), -self.speed

    def slower_than_others(self, remaining: int, others: Sequence["_Route"]) -> bool:
        """按现在的速度要等很久，而且别的线路还没有试过，或者明显更快。"""
        if self.speed * _PATIENCE_SEC >= remaining:
            return False
        return any(one.speed < 0 or one.speed > self.speed * _WORTH_SWITCHING for one in others if not one.resting)


_UNREACHABLE, _TIMED_OUT = "连接不上", "连接超时"


def _download(route: _Route, part: Path, size: int, others: Sequence[_Route],
              progress: Callable[[int], None], cancelled: Callable[[], bool]) -> None:
    """从一条线路下载完整个文件。中途断开但有进展时接着下，没有进展才算这条线路失败。"""
    while True:
        before = _size(part)
        try:
            return _resume(route, part, size, others, progress, cancelled)
        except httpx.TransportError:
            if _size(part) <= before:
                raise


def _resume(route: _Route, part: Path, size: int, others: Sequence[_Route],
            progress: Callable[[int], None], cancelled: Callable[[], bool]) -> None:
    have = _size(part)
    if have > size:
        part.unlink()
        have = 0
    if have == size:
        progress(have)
        return
    headers = {"User-Agent": "vat-downloader", "Accept-Encoding": "identity"}
    if have:
        headers["Range"] = f"bytes={have}-"
    timeout = httpx.Timeout(15, read=30)
    with httpx.Client(trust_env=route.use_system_proxy, follow_redirects=True, timeout=timeout) as client:
        with client.stream("GET", route.url, headers=headers) as response:
            response.raise_for_status()
            # 魔搭对小文件续传的内容是对的，状态码却是 200，所以以 Content-Range 写明的位置为准
            position = response.headers.get("content-range", "").removeprefix("bytes ").split("-")[0]
            if have and position and position != str(have):
                raise ValueError("续传的位置不对")
            if have and not position and response.status_code != 206:
                have = 0  # 这个地址不支持接着下，从头开始
            announced = response.headers.get("content-length")
            if announced and int(announced) != size - have:
                raise ValueError("文件大小与预期不符")
            with open(part, "ab" if have else "wb") as output:
                window_start, window_bytes = time.monotonic(), 0
                for block in response.iter_bytes():
                    if cancelled():
                        raise DownloadCancelled("下载已取消")
                    output.write(block)
                    route.works()
                    have += len(block)
                    window_bytes += len(block)
                    progress(have)
                    elapsed = time.monotonic() - window_start
                    if elapsed >= _WINDOW_SEC:
                        route.speed = window_bytes / elapsed
                        if route.slower_than_others(size - have, others):
                            raise _TooSlow()
                        window_start, window_bytes = time.monotonic(), 0
    if have != size:
        raise ValueError("连接中途断开")


def _proxy_choices() -> List[bool]:
    from urllib.request import getproxies
    return [False, True] if getproxies().keys() & {"http", "https", "all", "socks"} else [False]


def _reason(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"返回错误 {exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return _TIMED_OUT
    if isinstance(exc, httpx.TransportError):
        return _UNREACHABLE
    return str(exc) or type(exc).__name__


def _part(target: Path) -> Path:
    return target.with_name(target.name + ".part")


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(1024 * 1024 * 4):
            digest.update(block)
    return digest.hexdigest()


def _gb(size: int) -> str:
    return f"{size / 1024 ** 3:.1f} GB"
