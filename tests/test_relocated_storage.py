"""存储换位置、重复添加视频之后，已有的投稿信息和处理结果必须继续有效。"""
import os
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from vat.database import Database
from vat.models import DEFAULT_STAGE_SEQUENCE, SourceType, Task, TaskStatus, TaskStep, Video
from vat.utils.cache_metadata import CacheMetadata
from vat.utils.file_ops import matches_recorded_file


@pytest.fixture
def db(tmp_path):
    return Database(str(tmp_path / "db.sqlite"), output_base_dir=str(tmp_path / "videos"))


def _recorded(path: Path):
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


class TestMatchesRecordedFile:
    def test_same_file_after_directory_move(self, tmp_path):
        old = tmp_path / "disk1" / "v1" / "final.mp4"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"video")
        recorded = _recorded(old)
        new = tmp_path / "nas" / "v1" / "final.mp4"
        new.parent.mkdir(parents=True)
        shutil.copy2(old, new)
        assert matches_recorded_file(new, *recorded)

    def test_windows_style_recorded_path(self, tmp_path):
        path = tmp_path / "final.mp4"
        path.write_bytes(b"video")
        _, size, mtime = _recorded(path)
        assert matches_recorded_file(path, r"D:\VAT\v1\final.mp4", size, mtime)

    @pytest.mark.parametrize("change", ["name", "size", "mtime", "missing"])
    def test_changed_file_is_not_matched(self, tmp_path, change):
        path = tmp_path / "final.mp4"
        path.write_bytes(b"video")
        name, size, mtime = _recorded(path)
        if change == "name":
            name = "final.mkv"
        elif change == "size":
            size += 1
        elif change == "mtime":
            os.utime(path, ns=(mtime + 5_000_000, mtime + 5_000_000))
        else:
            size = None
        assert not matches_recorded_file(path, name, size, mtime)


def test_stage_cache_survives_storage_move(tmp_path):
    def snapshot(directory, size=100, mtime=1_700_000_000_123_456_789, model="m"):
        return {"model": model, "_input_fingerprint": {
            "path": f"{directory}/v1/original_raw.srt", "size": size, "mtime_ns": mtime}}

    (tmp_path / "out.srt").write_text("x")
    cache = CacheMetadata(version="1", video_id="v1")
    cache.update_substep("split", snapshot("/disk1"), "out.srt")
    cache.save(tmp_path)
    cache = CacheMetadata.load(tmp_path)

    # NFS 只存到微秒，末尾的纳秒会丢
    assert cache.is_substep_valid("split", snapshot("/nas", mtime=1_700_000_000_123_456_000))
    assert not cache.is_substep_valid("split", snapshot("/nas", size=101))
    assert not cache.is_substep_valid("split", snapshot("/nas", model="other"))


@pytest.mark.parametrize("uploaded", [True, False])
def test_readding_video_restarts_work_but_keeps_publication(db, monkeypatch, uploaded):
    from vat.pipeline import executor

    created = datetime(2026, 1, 2, 3, 4, 5)
    db.add_video(Video(
        id="v1", source_type=SourceType.YOUTUBE, source_url="https://youtube.com/watch?v=v1",
        title="原标题", metadata={"bilibili_bvid": "BV1", "bilibili_aid": 7}, created_at=created,
        processing_notes={"note": "人工备注"},
    ))
    for step in DEFAULT_STAGE_SEQUENCE if uploaded else DEFAULT_STAGE_SEQUENCE[:3]:
        db.add_task(Task(video_id="v1", step=step, status=TaskStatus.COMPLETED))
    monkeypatch.setattr(executor, "resolve_video_identity_from_source",
                        lambda source, source_type: (source, "v1"))

    executor.create_video_from_source("https://youtu.be/v1", db, SourceType.YOUTUBE)

    video = db.get_video("v1")
    assert video.metadata["bilibili_bvid"] == "BV1" and video.metadata["bilibili_aid"] == 7
    assert (video.title, video.created_at, video.source_url) == ("原标题", created, "https://youtu.be/v1")
    assert video.processing_notes == {"note": "人工备注"}
    tasks = db.get_tasks("v1")
    assert sorted(t.step.value for t in tasks) == sorted(s.value for s in DEFAULT_STAGE_SEQUENCE)
    done = {t.step for t in tasks if t.status == TaskStatus.COMPLETED}
    assert done == ({TaskStep.UPLOAD} if uploaded else set())


def test_original_lookup_never_picks_masked_or_partial_output(tmp_path):
    from vat.pipeline.executor import VideoProcessor

    stub = SimpleNamespace(output_dir=tmp_path, video_id="v1", video=SimpleNamespace(metadata={}))
    for name in ("masked.mp4", "final.mp4", "final.tmp.mp4"):
        (tmp_path / name).write_bytes(b"x")
    assert VideoProcessor._find_video_file(stub) is None
    (tmp_path / "v1.mp4").write_bytes(b"x")
    assert VideoProcessor._find_video_file(stub) == tmp_path / "v1.mp4"


def test_publishing_never_falls_back_to_the_original(tmp_path):
    from vat.services.bilibili_support import resolve_video_file

    config = SimpleNamespace(
        storage=SimpleNamespace(output_dir=str(tmp_path)),
        embedder=SimpleNamespace(output_container="mp4"),
    )
    directory = tmp_path / "v1"
    directory.mkdir()
    (directory / "v1.mp4").write_bytes(b"original without subtitles")
    video = SimpleNamespace(id="v1", output_dir=str(directory))
    assert resolve_video_file(video, config) is None
    (directory / "final.mp4").write_bytes(b"final")
    assert resolve_video_file(video, config) == directory / "final.mp4"
