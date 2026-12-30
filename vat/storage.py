"""视频文件的统一存取层。

其余代码只需要知道三件事：
- 每个视频有一个目录，用 `video_dir(video_id)` 得到；
- 写大文件用 `with storage.writing(目标路径) as 临时路径:`，写完后目标处就是完整的新文件；
- 网页操作前调用 `require_online()`，存储没有连接时会立即给出中文提示；处理视频前调用
  `wait_online()`，等它恢复。

文件实际放在本机还是网络存储、写入时先放在哪里、断网时怎样等待，都由这里处理。
存储与本机不在同一块盘时，下载和压制的中间文件留在本机工作目录，只有成品写入存储。
"""
import errno
import os
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path, PurePath
from typing import Callable, Dict, List, Optional
from uuid import uuid4

from .utils.logger import setup_logger

logger = setup_logger("storage")

MARKER_NAME = ".vat_storage_root"
_UPLOADS = "_uploads"
_JOB_LOGS = "_job_logs"
_PROBE_TIMEOUT_S = 10
_READY_CACHE_S = 5
_RETRY_INTERVAL_S = 15
_MAX_WAIT_S = 6 * 3600
_COPY_CHUNK = 8 * 1024 * 1024
# 本机工作目录至少留出这么多空间，不够时直接在存储上写
_MIN_FREE_BYTES = 10 * 1024 ** 3
_DOWNLOAD_FREE_BYTES = 60 * 1024 ** 3
# 等待也不会好转的错误，立即报告
_FULL_ERRNOS = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
_PERMANENT_ERRNOS = _FULL_ERRNOS | {errno.EACCES, errno.EPERM, errno.EROFS, errno.EFBIG}


class StorageOffline(RuntimeError):
    """存储没有连接。文件没有丢失，连接恢复后重试即可。"""


class StorageFull(RuntimeError):
    """存储空间不足或不允许写入。"""


# 输出目录 → 工作目录。由 StorageConfig 登记，调用方只需要给出输出目录。
_registered: Dict[str, str] = {}


def register(output_dir: str, work_dir: str) -> None:
    _registered[str(output_dir)] = str(work_dir or "")


class Storage:
    """一个逻辑存储。文件在本机还是网络上，调用方不需要知道。"""

    def __init__(self, output_dir: str, work_dir: str = ""):
        self.root = Path(output_dir)
        # 单独一层目录，其中的内容全部由本模块产生，可以放心清理
        self.work_dir = Path(work_dir) / "processing" if work_dir else None
        self._ready_at = 0.0

    @classmethod
    def at(cls, output_dir: str) -> "Storage":
        return cls(str(output_dir), _registered.get(str(output_dir), ""))

    # ---- 位置 ----

    def video_dir(self, video_id: str) -> Path:
        """这个视频的唯一目录。"""
        return self.root / video_id

    @property
    def uploads_dir(self) -> Path:
        """从网页上传的原片存放的目录。"""
        return self.root / _UPLOADS

    @property
    def job_logs_dir(self) -> Path:
        """几台机器共用数据库时，任务日志存放的目录。"""
        return self.root / _JOB_LOGS

    def here(self, recorded: str) -> str:
        """数据库里记的上传文件路径，换算成在这台机器上的路径：各机器的挂载位置可以不同，也可能搬过家。"""
        path = PurePath(recorded)
        if "://" in recorded or path.parent.name != _UPLOADS:
            return recorded
        return str(self.uploads_dir / path.name)

    def activity_dirs(self, video_id: str) -> List[Path]:
        """正在写入的文件可能出现的目录，用于显示下载进度。"""
        dirs = [self.video_dir(video_id)]
        if self.work_dir is not None:
            dirs.append(self.work_dir / video_id)
        return dirs

    def download_dir(self, video_id: str) -> Path:
        """下载过程文件放置的目录：存储在另一块盘上时用本机工作目录。"""
        target = self.video_dir(video_id)
        return self._local_dir(target, _DOWNLOAD_FREE_BYTES) or target

    def intermediate_path(self, near: Path, name: str) -> Path:
        """只在本机使用、不需要保存的大文件的路径。"""
        near = Path(near)
        size = near.stat().st_size if near.is_file() else 0
        return (self._local_dir(near.parent, size * 2 + _MIN_FREE_BYTES) or near.parent) / name

    def _local_dir(self, target_dir: Path, need_bytes: int) -> Optional[Path]:
        """目标在另一块盘上且本机空间足够时，返回本机工作目录。"""
        if self.work_dir is None:
            return None
        local = self.work_dir / target_dir.name
        try:
            local.mkdir(parents=True, exist_ok=True)
            if local.stat().st_dev == _existing_parent(target_dir).stat().st_dev:
                _remove_if_empty(local)
                return None
            if shutil.disk_usage(local).free < need_bytes:
                logger.info(f"本机工作目录空间不足 {need_bytes >> 30} GB，直接在存储上写")
                _remove_if_empty(local)
                return None
        except OSError as exc:
            logger.warning(f"本机工作目录不可用，直接在存储上写: {exc}")
            return None
        return local

    # ---- 在线检查 ----

    def require_online(self, expect_files: bool = False) -> None:
        """确认存储可用。

        expect_files 表示以前已经有视频存在这里：此时目录不存在或空无一物，
        说明存储没有连上，不能新建目录，否则新文件会写进本机的空挂载点。
        """
        if time.monotonic() - self._ready_at < _READY_CACHE_S:
            return
        state = self._probe()
        if state == "timeout":
            raise StorageOffline("存储没有响应，请检查网络或存储设备。恢复后重试即可，已有文件不受影响。")
        if state != "ready":
            if expect_files:
                raise StorageOffline("找不到以前处理过的视频文件，存储可能没有连接。连接恢复后重试即可。")
            self.initialize()
        self._ready_at = time.monotonic()

    def wait_online(self, expect_files: bool = False) -> None:
        """处理视频前调用：存储暂时断开时等它恢复，等太久才报错。"""
        deadline = time.monotonic() + _MAX_WAIT_S
        while True:
            try:
                return self.require_online(expect_files)
            except StorageOffline as exc:
                if time.monotonic() >= deadline:
                    raise
                logger.warning(f"{str(exc).split('。')[0]}。恢复后自动继续，{_RETRY_INTERVAL_S} 秒后再看一次")
                time.sleep(_RETRY_INTERVAL_S)

    def initialize(self) -> None:
        """建立（或重新启用）存储目录。"""
        self.root.mkdir(parents=True, exist_ok=True)
        marker = self.root / MARKER_NAME
        if not marker.exists():
            marker.write_text("VAT 视频存储目录\n", encoding="utf-8")

    def state(self) -> str:
        """ready、missing（目录不存在）、empty（目录为空）或 timeout（没有响应）。"""
        return self._probe()

    def _probe(self) -> str:
        result = []

        def look():
            try:
                with os.scandir(self.root) as entries:
                    result.append("ready" if next(entries, None) is not None else "empty")
            except (FileNotFoundError, NotADirectoryError):
                result.append("missing")
            except OSError as exc:
                logger.warning(f"存储读取失败: {exc}")
                result.append("timeout")

        thread = threading.Thread(target=look, daemon=True, name="storage-probe")
        thread.start()
        thread.join(_PROBE_TIMEOUT_S)
        return result[0] if result else "timeout"

    # ---- 写入 ----

    def _make_dir(self, directory: Path) -> None:
        """存储确实连着时才建目录：没有连上时会建在本机的空挂载点里，写入也可能一直卡住。"""
        if self._probe() != "ready":
            raise OSError(errno.ENOTCONN, "存储没有连接或没有响应")
        directory.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def writing(self, target: Path, size_hint: int = 0,
                on_wait: Optional[Callable[[str], None]] = None):
        """给出临时路径用于写入；正常结束后 target 成为完整的新文件，出错时旧文件不变。"""
        target = Path(target)
        local = self._local_dir(target.parent, size_hint * 2 + _MIN_FREE_BYTES)
        if local is None and not target.parent.is_dir():
            self._make_dir(target.parent)
        staged = (local or target.parent) / f".{target.stem}.embed.part{target.suffix}"
        staged.unlink(missing_ok=True)
        try:
            yield staged
            if not staged.exists() or staged.stat().st_size <= 0:
                raise RuntimeError("输出文件为空或不存在，拒绝发布")
            self.publish(staged, target, on_wait)
        finally:
            staged.unlink(missing_ok=True)
            if local is not None:
                _remove_if_empty(local)

    def publish(self, source: Path, target: Path,
                on_wait: Optional[Callable[[str], None]] = None) -> None:
        """把写好的文件放到 target。任何时刻 target 要么是旧文件，要么是完整的新文件。"""
        source, target = Path(source), Path(target)
        if _on_same_disk(source, target.parent):
            os.replace(source, target)
            return
        part = target.with_name(f".{target.name}.{uuid4().hex[:8]}.part")
        deadline = time.monotonic() + _MAX_WAIT_S
        try:
            while True:
                try:
                    self._make_dir(target.parent)
                    _copy_durably(source, part)
                    os.replace(part, target)
                    _fsync_dir(target.parent)
                    break
                except OSError as exc:
                    if exc.errno in _PERMANENT_ERRNOS:
                        reason = "空间不足" if exc.errno in _FULL_ERRNOS else "不允许写入"
                        raise StorageFull(f"存储{reason}，成品没有保存: {exc}") from exc
                    if time.monotonic() > deadline:
                        raise StorageOffline("存储长时间没有恢复，成品没有保存。恢复后重新处理即可。") from exc
                    logger.warning(f"写入存储失败，{_RETRY_INTERVAL_S} 秒后重试: {exc}")
                    if on_wait:
                        on_wait("等待存储恢复，恢复后自动继续")
                    time.sleep(_RETRY_INTERVAL_S)
        finally:
            try:
                part.unlink(missing_ok=True)
            except OSError:
                pass
        source.unlink(missing_ok=True)

    # ---- 删除 ----

    def delete_video(self, video_id: str, include_source: bool = False, source: str = "") -> List[str]:
        """删除视频文件。默认只删处理产物并保留原片，include_source 时全部删除。

        source 是视频记录里的来源；它是从网页上传的那份文件时一起删除，其他位置的原片不动。
        """
        from .utils.file_ops import delete_processed_files

        directory = self.video_dir(video_id)
        if self.work_dir is not None:
            shutil.rmtree(self.work_dir / video_id, ignore_errors=True)
        if include_source and Path(source).parent == self.uploads_dir:
            Path(source).unlink(missing_ok=True)
        if not directory.exists():
            return []
        if not include_source:
            return delete_processed_files(directory)
        shutil.rmtree(directory)
        return [str(directory)]

    def remove_stale_work_files(self, max_age_days: int = 7) -> int:
        """清理异常退出后留在本机工作目录、已多天没有变化的中间文件。"""
        if self.work_dir is None or not self.work_dir.is_dir():
            return 0
        oldest = time.time() - max_age_days * 86400
        removed = 0
        for directory in self.work_dir.iterdir():
            if not directory.is_dir():
                continue
            try:
                newest = max([p.stat().st_mtime for p in directory.rglob("*")] + [directory.stat().st_mtime])
            except FileNotFoundError:  # 正在使用，刚刚又删掉了一个文件
                continue
            if newest < oldest:
                shutil.rmtree(directory, ignore_errors=True)
                removed += 1
        return removed


def storage_for_file(path: Path) -> Storage:
    """根据文件位置找到所属的存储；不属于已知存储时按普通目录处理。"""
    path = Path(path)
    for output_dir, work_dir in _registered.items():
        # 输出目录可能经过软链接，两边都换成真实位置再比较
        if Path(output_dir) in path.parents or Path(output_dir).resolve() in path.resolve().parents:
            return Storage(output_dir, work_dir)
    return Storage(str(path.parent.parent))


def _on_same_disk(source: Path, directory: Path) -> bool:
    try:
        return source.stat().st_dev == directory.stat().st_dev
    except OSError:  # 目录还没有建，或者存储刚好断开
        return False


def _existing_parent(directory: Path) -> Path:
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent
    return directory


def _remove_if_empty(directory: Path) -> None:
    try:
        directory.rmdir()
    except OSError:
        pass


def _copy_durably(source: Path, target: Path) -> None:
    """复制并确认已写到磁盘上，大小不一致视为失败。"""
    with open(source, "rb") as reader, open(target, "wb") as writer:
        while chunk := reader.read(_COPY_CHUNK):
            writer.write(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    shutil.copystat(source, target)
    if target.stat().st_size != source.stat().st_size:
        raise OSError(errno.EIO, "写入存储的文件大小不一致", str(target))


def _fsync_dir(directory: Path) -> None:
    """让改名也落盘。Windows 不支持打开目录，跳过。"""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
