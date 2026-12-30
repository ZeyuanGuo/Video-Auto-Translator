"""存储层：跨盘写入、断线、空间不足、进程中断、多处存放。"""
import errno
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from vat import storage as storage_module
from vat.models import SourceType, Video
from vat.storage import MARKER_NAME, Storage, StorageFull, StorageOffline


@pytest.fixture
def other_disk(tmp_path):
    """与 tmp_path 不在同一文件系统的目录，模拟网络存储。"""
    import shutil
    import tempfile
    if not Path("/dev/shm").is_dir() or os.stat("/dev/shm").st_dev == tmp_path.stat().st_dev:
        pytest.skip("需要两个不同的文件系统")
    path = Path(tempfile.mkdtemp(prefix="vat-storage-test-", dir="/dev/shm"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def small_thresholds(monkeypatch):
    monkeypatch.setattr(storage_module, "_MIN_FREE_BYTES", 1024)
    monkeypatch.setattr(storage_module, "_DOWNLOAD_FREE_BYTES", 1024)
    monkeypatch.setattr(storage_module, "_RETRY_INTERVAL_S", 0.05)


def _remote(other_disk, tmp_path):
    store = Storage(str(other_disk / "videos"), str(tmp_path / "work"))
    store.require_online()
    store.video_dir("v1").mkdir()
    return store


class TestWriting:
    def test_remote_target_is_written_locally_then_published(self, other_disk, tmp_path):
        store = _remote(other_disk, tmp_path)
        target = store.video_dir("v1") / "final.mp4"
        target.write_bytes(b"old")
        with store.writing(target) as staged:
            assert tmp_path in staged.parents
            staged.write_bytes(b"new content")
            assert target.read_bytes() == b"old"
            assert [p.name for p in target.parent.iterdir()] == ["final.mp4"]
        assert target.read_bytes() == b"new content"
        assert [p.name for p in target.parent.iterdir()] == ["final.mp4"]
        assert not (tmp_path / "work" / "processing" / "v1").exists()

    def test_same_disk_renames_without_second_copy(self, tmp_path, monkeypatch):
        store = Storage(str(tmp_path / "videos"), str(tmp_path / "work"))
        store.require_online()
        store.video_dir("v1").mkdir()
        monkeypatch.setattr(storage_module, "_copy_durably",
                            lambda *_: pytest.fail("同一块盘不应复制"))
        target = store.video_dir("v1") / "final.mp4"
        with store.writing(target) as staged:
            assert staged.parent == target.parent
            staged.write_bytes(b"x")
        assert target.read_bytes() == b"x"

    @pytest.mark.parametrize("content", [None, b""])
    def test_empty_output_keeps_old_file(self, other_disk, tmp_path, content):
        store = _remote(other_disk, tmp_path)
        target = store.video_dir("v1") / "final.mp4"
        target.write_bytes(b"old")
        with pytest.raises(RuntimeError, match="输出文件为空"):
            with store.writing(target) as staged:
                if content is not None:
                    staged.write_bytes(content)
        assert target.read_bytes() == b"old"

    def test_encode_error_keeps_old_file_and_cleans_up(self, other_disk, tmp_path):
        store = _remote(other_disk, tmp_path)
        target = store.video_dir("v1") / "final.mp4"
        target.write_bytes(b"old")
        with pytest.raises(ValueError):
            with store.writing(target) as staged:
                staged.write_bytes(b"half")
                raise ValueError("ffmpeg 失败")
        assert target.read_bytes() == b"old"
        assert not list((tmp_path / "work").rglob("*.mp4"))

    def test_small_local_disk_falls_back_to_storage(self, other_disk, tmp_path, monkeypatch):
        store = _remote(other_disk, tmp_path)
        monkeypatch.setattr(storage_module, "_MIN_FREE_BYTES", 1 << 60)
        monkeypatch.setattr(storage_module, "_DOWNLOAD_FREE_BYTES", 1 << 60)
        target = store.video_dir("v1") / "final.mp4"
        with store.writing(target) as staged:
            assert staged.parent == target.parent
            staged.write_bytes(b"x")
        assert store.download_dir("v1") == store.video_dir("v1")

    def test_outage_waits_and_resumes_without_reencoding(self, other_disk, tmp_path, monkeypatch):
        store = _remote(other_disk, tmp_path)
        target = store.video_dir("v1") / "final.mp4"
        real_copy, attempts, messages = storage_module._copy_durably, [], []

        def flaky(source, part):
            attempts.append(1)
            if len(attempts) < 4:
                part.write_bytes(b"ha")
                raise OSError(errno.EIO, "server not responding")
            real_copy(source, part)

        monkeypatch.setattr(storage_module, "_copy_durably", flaky)
        with store.writing(target, on_wait=messages.append) as staged:
            staged.write_bytes(b"complete")
        assert target.read_bytes() == b"complete" and len(attempts) == 4
        assert messages[0].startswith("等待存储恢复")
        assert [p.name for p in target.parent.iterdir()] == ["final.mp4"]

    def test_unmounted_during_encoding_keeps_the_result_until_it_is_back(self, tmp_path, other_disk, monkeypatch):
        """压制期间存储被卸载，只剩空的挂载点：成品留在本机，重新连上后再写过去。"""
        store = _remote(other_disk, tmp_path)
        target, away = store.video_dir("v1") / "final.mp4", other_disk.with_name(other_disk.name + "-away")
        naps = []

        def back_after_two(_seconds):
            naps.append(list(store.root.iterdir()))
            if len(naps) == 2:
                store.root.rmdir()
                away.rename(store.root)

        monkeypatch.setattr(storage_module.time, "sleep", back_after_two)
        with store.writing(target) as staged:
            staged.write_bytes(b"complete")
            store.root.rename(away)
            store.root.mkdir()
        assert target.read_bytes() == b"complete" and naps == [[], []]

    def test_full_disk_reports_immediately(self, other_disk, tmp_path, monkeypatch):
        store = _remote(other_disk, tmp_path)
        target = store.video_dir("v1") / "final.mp4"
        target.write_bytes(b"old")

        def full(_source, part):
            part.write_bytes(b"ha")
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(storage_module, "_copy_durably", full)
        with pytest.raises(StorageFull, match="空间不足"):
            with store.writing(target) as staged:
                staged.write_bytes(b"complete")
        assert target.read_bytes() == b"old"
        assert [p.name for p in target.parent.iterdir()] == ["final.mp4"]

    @pytest.mark.parametrize("moment", ["encoding", "copying"])
    def test_killed_process_leaves_old_file_and_rerun_succeeds(self, other_disk, tmp_path, moment):
        store = _remote(other_disk, tmp_path)
        target = store.video_dir("v1") / "final.mp4"
        target.write_bytes(b"old")
        script = textwrap.dedent("""
            import sys, time
            from pathlib import Path
            from vat import storage as s
            s._MIN_FREE_BYTES = 1024
            store = s.Storage(sys.argv[1], sys.argv[2])
            def slow(source, part):
                part.write_bytes(b"half"); print("READY", flush=True); time.sleep(60)
            s._copy_durably = slow
            with store.writing(Path(sys.argv[3])) as staged:
                staged.write_bytes(b"half")
                if sys.argv[4] == "encoding":
                    print("READY", flush=True); time.sleep(60)
        """)
        process = subprocess.Popen(
            [sys.executable, "-c", script, str(store.root), str(tmp_path / "work"), str(target), moment],
            stdout=subprocess.PIPE, text=True,
        )
        assert process.stdout.readline().strip() == "READY"
        process.send_signal(signal.SIGKILL)
        process.wait()
        assert target.read_bytes() == b"old"
        with store.writing(target) as staged:
            assert not staged.exists()
            staged.write_bytes(b"new")
        assert target.read_bytes() == b"new"


class TestOnlineCheck:
    def test_first_use_creates_directory(self, tmp_path):
        store = Storage(str(tmp_path / "a" / "videos"))
        store.require_online()
        assert (tmp_path / "a" / "videos" / MARKER_NAME).exists()
        Storage(str(tmp_path / "a" / "videos")).require_online(expect_files=True)

    @pytest.mark.parametrize("mount_point_exists", [True, False])
    def test_unmounted_storage_is_never_recreated(self, tmp_path, mount_point_exists):
        root = tmp_path / "nas" / "videos"
        if mount_point_exists:
            root.mkdir(parents=True)
        with pytest.raises(StorageOffline, match="存储可能没有连接"):
            Storage(str(root)).require_online(expect_files=True)
        assert root.exists() == mount_point_exists
        assert not mount_point_exists or not list(root.iterdir())

    def test_hanging_storage_returns_quickly(self, tmp_path, monkeypatch):
        monkeypatch.setattr(storage_module, "_PROBE_TIMEOUT_S", 0.1)
        monkeypatch.setattr(storage_module.os, "scandir", lambda _p: time.sleep(5))
        started = time.monotonic()
        with pytest.raises(StorageOffline, match="没有响应"):
            Storage(str(tmp_path)).require_online()
        assert time.monotonic() - started < 2

    def test_processing_waits_for_storage_to_come_back(self, tmp_path, monkeypatch):
        root, away = tmp_path / "videos", tmp_path / "断开"
        (root / "v1").mkdir(parents=True)
        root.rename(away)
        pauses = []

        def pause(seconds):
            pauses.append(seconds)
            if len(pauses) == 2:
                away.rename(root)

        monkeypatch.setattr(storage_module.time, "sleep", pause)
        Storage(str(root)).wait_online(expect_files=True)
        assert len(pauses) == 2
        root.rename(away)
        monkeypatch.setattr(storage_module, "_MAX_WAIT_S", 0)
        with pytest.raises(StorageOffline):
            Storage(str(root)).wait_online(expect_files=True)

    def test_user_can_continue_after_emptying_the_folder(self, tmp_path):
        root = tmp_path / "videos"
        root.mkdir()
        store = Storage(str(root))
        with pytest.raises(StorageOffline):
            store.require_online(expect_files=True)
        store.initialize()
        store.require_online(expect_files=True)


class TestDelete:
    def test_keeps_original_unless_asked(self, tmp_path):
        store = Storage(str(tmp_path))
        directory = tmp_path / "video"
        directory.mkdir()
        for name in ("original.mp4", "final.mp4", "translated.srt"):
            (directory / name).write_bytes(b"x")
        store.delete_video("video")
        assert [p.name for p in directory.iterdir()] == ["original.mp4"]
        store.delete_video("video", include_source=True)
        assert not directory.exists()

    def test_full_delete_also_removes_web_upload(self, tmp_path):
        store = Storage(str(tmp_path / "main"))
        upload = tmp_path / "main" / "_uploads" / "a.mp4"
        outside = tmp_path / "mine.mp4"
        for name in ("_uploads", "new", "both"):
            (tmp_path / "main" / name).mkdir(parents=True)
        upload.write_bytes(b"x")
        outside.write_bytes(b"x")
        os.link(upload, tmp_path / "main" / "new" / "original.mp4")  # Windows 上是硬链接
        (tmp_path / "main" / "both" / "original.mp4").symlink_to(outside)
        store.delete_video("new", include_source=True, source=str(upload))
        store.delete_video("both", include_source=True, source=str(outside))
        assert not upload.exists() and outside.exists()


@pytest.mark.parametrize("state", ["empty", "timeout", "missing"])
def test_nothing_is_written_until_the_storage_is_back(tmp_path, monkeypatch, state):
    """NAS 掉线时挂载点是本机的空目录，写进去会占满系统盘，而且以后会被当成已连接。"""
    store = Storage(str(tmp_path / "nas"), str(tmp_path / "work"))
    source = tmp_path / "final.mp4"
    source.write_bytes(b"video")
    target = tmp_path / "nas" / "v1" / "final.mp4"
    target.parent.mkdir(parents=True)
    states, waits = iter([state, state, "ready"]), []
    monkeypatch.setattr(storage_module, "_on_same_disk", lambda *_: False)
    monkeypatch.setattr(store, "_probe", lambda: next(states))
    monkeypatch.setattr(storage_module.time, "sleep", lambda _s: waits.append(list(target.parent.iterdir())))
    store.publish(source, target)
    assert waits == [[], []] and target.read_bytes() == b"video"


def test_backup_does_not_create_folders_on_an_empty_mount_point(tmp_path, monkeypatch):
    from vat.database import Database
    db = Database(str(tmp_path / "db.sqlite"), output_base_dir=str(tmp_path / "nas"))
    (tmp_path / "nas").mkdir()
    db.db_path.touch()
    monkeypatch.setattr(db.storage, "state", lambda: "ready")  # 检查之后才掉线
    monkeypatch.setattr(db.storage, "_probe", lambda: "empty")
    with pytest.raises(OSError, match="没有连接"):
        db.backup_daily()
    assert list((tmp_path / "nas").iterdir()) == []


def test_storage_is_recognised_through_a_symlink(tmp_path):
    (tmp_path / "disk" / "videos" / "v1").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "disk")
    storage_module.register(str(tmp_path / "link" / "videos"), str(tmp_path / "work"))
    for path in (tmp_path / "link" / "videos" / "v1" / "a.mp4", tmp_path / "disk" / "videos" / "v1" / "a.mp4"):
        assert storage_module.storage_for_file(path).work_dir == tmp_path / "work" / "processing"


def test_web_upload_is_found_from_a_machine_with_another_mount_point(tmp_path):
    """同一个 NAS，在处理视频的机器上是 /mnt/nas，在存储服务器上是 /srv/vat。"""
    from vat.database import Database
    from vat.downloaders.local import LocalImporter
    nas = tmp_path / "真实位置"
    mounts = [tmp_path / "mnt" / "nas", tmp_path / "srv" / "vat"]
    (nas / "videos" / "_uploads").mkdir(parents=True)
    for mount in mounts:
        mount.parent.mkdir()
        mount.symlink_to(nas)
    here, there = (Database(str(tmp_path / "db.sqlite"), output_base_dir=str(mount / "videos")) for mount in mounts)
    uploaded = here.storage.uploads_dir / "直播 1.mp4"
    uploaded.write_bytes(b"video")
    here.add_video(Video(id="v1", source_type=SourceType.LOCAL, source_url=str(uploaded), title="直播"))
    here.add_video(Video(id="v2", source_type=SourceType.LOCAL, source_url="/别处/原片.mp4", title="不在存储里"))
    here.add_video(Video(id="v3", source_type=SourceType.DIRECT_URL, source_url="https://a.com/_uploads/x.mp4", title="链接"))
    directory = here.storage.video_dir("v1")
    directory.mkdir()
    LocalImporter()._create_link(uploaded, directory / "original.mp4")
    mounts[0].unlink()  # 只剩另一台机器的挂载点

    video = there.get_video("v1")
    assert video.source_url == str(mounts[1] / "videos" / "_uploads" / "直播 1.mp4")
    assert Path(video.source_url).read_bytes() == b"video"
    assert (Path(video.output_dir) / "original.mp4").read_bytes() == b"video"
    assert there.get_video("v2").source_url == "/别处/原片.mp4"
    assert there.get_video("v3").source_url == "https://a.com/_uploads/x.mp4"


def test_stale_work_files_are_removed(tmp_path):
    store = Storage(str(tmp_path / "videos"), str(tmp_path / "work"))
    old, fresh = (tmp_path / "work" / "processing" / name for name in ("old", "fresh"))
    for directory in (old, fresh):
        directory.mkdir(parents=True)
        (directory / "a.part").write_bytes(b"x")
    past = time.time() - 30 * 86400
    os.utime(old / "a.part", (past, past))
    os.utime(old, (past, past))
    assert store.remove_stale_work_files() == 1
    assert not old.exists() and fresh.exists()
