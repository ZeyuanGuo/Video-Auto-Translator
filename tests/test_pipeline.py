"""
pipeline 模块单元测试

测试 create_video_from_url、ProgressTracker、Pipeline 异常层次、
VideoProcessor.process() 调度逻辑（mock _run_* 方法验证编排行为）。
"""
import os
import shutil
import inspect
import tempfile
import logging
import copy
import pytest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
from vat.database import Database
from vat.models import (
    Video, Task, TaskStep, TaskStatus, SourceType, Playlist,
    DEFAULT_STAGE_SEQUENCE,
)


@pytest.fixture
def db():
    fd, path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    database = Database(path)
    yield database
    os.unlink(path)


class TestCreateVideoFromUrl:

    def test_first_creation_creates_7_pending_tasks(self, db):
        from vat.pipeline.executor import create_video_from_url
        video_id = create_video_from_url("https://youtube.com/watch?v=test1", db)
        tasks = db.get_tasks(video_id)
        assert len(tasks) == 7
        assert all(t.status == TaskStatus.PENDING for t in tasks)

    def test_covers_all_steps(self, db):
        from vat.pipeline.executor import create_video_from_url
        video_id = create_video_from_url("https://youtube.com/watch?v=test2", db)
        task_steps = {t.step for t in db.get_tasks(video_id)}
        assert task_steps == set(DEFAULT_STAGE_SEQUENCE)

    def test_same_url_same_id(self, db):
        from vat.pipeline.executor import create_video_from_url
        url = "https://youtube.com/watch?v=dup"
        assert create_video_from_url(url, db) == create_video_from_url(url, db)

    def test_duplicate_no_extra_tasks(self, db):
        from vat.pipeline.executor import create_video_from_url
        url = "https://youtube.com/watch?v=dup2"
        vid = create_video_from_url(url, db)
        create_video_from_url(url, db)
        assert len(db.get_tasks(vid)) == 7

    def test_duplicate_resets_completed(self, db):
        from vat.pipeline.executor import create_video_from_url
        url = "https://youtube.com/watch?v=reset"
        vid = create_video_from_url(url, db)
        db.update_task_status(vid, TaskStep.DOWNLOAD, TaskStatus.COMPLETED)
        create_video_from_url(url, db)
        assert all(t.status == TaskStatus.PENDING for t in db.get_tasks(vid))


class TestProgressTracker:

    def _make(self, stages, callback=None):
        from vat.pipeline.progress import ProgressTracker
        return ProgressTracker(stages=stages, callback=callback)

    def test_initial_zero(self):
        assert self._make(['a', 'b']).get_overall_progress() == 0.0

    def test_one_of_two_stages(self):
        t = self._make(['a', 'b'])
        t.start_stage('a'); t.complete_stage('a')
        assert abs(t.get_overall_progress() - 0.5) < 0.01

    def test_all_complete(self):
        t = self._make(['a', 'b'])
        for s in ['a', 'b']:
            t.start_stage(s); t.complete_stage(s)
        assert abs(t.get_overall_progress() - 1.0) < 0.01

    def test_partial_items(self):
        t = self._make(['x', 'y'])
        t.start_stage('x'); t.set_total_items(4); t.increment_completed(2)
        assert abs(t.get_overall_progress() - 0.25) < 0.01

    def test_callback_fires(self):
        msgs = []
        t = self._make(['a'], callback=lambda p, m: msgs.append(p))
        t.start_stage('a'); t.complete_stage('a')
        assert len(msgs) >= 2

    def test_progress_info(self):
        t = self._make(['a', 'b'])
        t.start_stage('a'); t.complete_stage('a')
        info = t.get_progress_info()
        assert 'a' in info['completed_stages']
        assert info['stages']['a']['progress'] == 1.0
        assert info['stages']['b']['progress'] == 0.0

    def test_set_stage_progress(self):
        t = self._make(['embed'])
        t.start_stage('embed'); t.set_stage_progress(0.6)
        assert abs(t.get_overall_progress() - 0.6) < 0.01

    def test_empty_stages(self):
        assert self._make([]).get_overall_progress() == 0.0

    def test_download_events(self):
        from vat.pipeline.progress import ProgressEvent
        t = self._make(['download'])
        t.start_stage('download')
        t.report_event(ProgressEvent.DOWNLOAD_INFO_FETCHED)
        assert abs(t.get_overall_progress() - 0.2) < 0.01
        t.report_event(ProgressEvent.DOWNLOAD_VIDEO_DONE)
        assert abs(t.get_overall_progress() - 0.8) < 0.01


class TestPipelineExceptions:

    def test_subclass_hierarchy(self):
        from vat.pipeline.exceptions import (
            PipelineError, ASRError, TranslateError,
            EmbedError, DownloadError, UploadError,
        )
        for cls in [ASRError, TranslateError, EmbedError, DownloadError, UploadError]:
            assert issubclass(cls, PipelineError)
            assert issubclass(cls, Exception)

    def test_original_error(self):
        from vat.pipeline.exceptions import ASRError
        orig = ValueError("orig")
        err = ASRError("msg", original_error=orig)
        assert err.original_error is orig
        assert str(err) == "msg"

    def test_catch_generic(self):
        from vat.pipeline.exceptions import PipelineError, DownloadError
        with pytest.raises(PipelineError):
            raise DownloadError("fail")


class TestVideoProcessorInterface:

    def test_init_params(self):
        from vat.pipeline.executor import VideoProcessor
        sig = inspect.signature(VideoProcessor.__init__)
        params = set(sig.parameters.keys())
        for p in ['video_id', 'config', 'gpu_id', 'force', 'video_index', 'total_videos']:
            assert p in params, f"缺少参数 {p}"

    def test_process_has_steps_param(self):
        from vat.pipeline.executor import VideoProcessor
        sig = inspect.signature(VideoProcessor.process)
        assert 'steps' in sig.parameters
        assert 'force' not in sig.parameters

    def test_stage_methods_exist(self):
        from vat.pipeline.executor import VideoProcessor
        members = {m[0] for m in inspect.getmembers(VideoProcessor, predicate=inspect.isfunction)}
        for method in ['_run_download', '_run_whisper', '_run_split',
                       '_run_optimize', '_run_translate', '_run_embed', '_run_upload']:
            assert method in members, f"缺少方法 {method}"

    def test_processor_preserves_parent_cuda_visibility(self, tmp_path, monkeypatch):
        from vat.pipeline.executor import VideoProcessor
        from vat.config import load_config

        config = load_config()
        db_path = str(tmp_path / "visibility.db")
        config.storage.database_path = db_path
        config.storage.output_dir = str(tmp_path / "outputs")
        db = Database(db_path, output_base_dir=config.storage.output_dir)
        db.add_video(Video(id="visible", source_type=SourceType.YOUTUBE, source_url="https://youtube.com/watch?v=visible"))
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")

        VideoProcessor(video_id="visible", config=config, gpu_id=0)

        assert os.environ["CUDA_VISIBLE_DEVICES"] == "2"


# ==================== VideoProcessor.process() 调度逻辑 mock 测试 ====================

def _make_vp(tmp_path, force=False, video_metadata=None):
    """
    构造可控的 VideoProcessor 实例（绕过真实 __init__，手动注入依赖）
    
    返回 (vp, db) 元组，所有 _run_* 方法已替换为返回 True 的 mock。
    """
    from vat.pipeline.executor import VideoProcessor
    from vat.config import load_config

    db_path = str(tmp_path / "test.db")
    database = Database(db_path)

    # 添加测试视频
    v = Video(
        id="test_vid", source_type=SourceType.YOUTUBE,
        source_url="https://youtube.com/watch?v=test",
        title="Test", output_dir=str(tmp_path / "output"),
        metadata=video_metadata or {},
    )
    database.add_video(v)
    for step in DEFAULT_STAGE_SEQUENCE:
        database.add_task(Task(video_id="test_vid", step=step, status=TaskStatus.PENDING))

    # 创建输出目录
    (tmp_path / "output").mkdir(exist_ok=True)

    # 绕过 __init__，手动构造实例
    vp = object.__new__(VideoProcessor)
    config = load_config()
    # 覆盖存储路径
    config.storage.database_path = db_path
    config.storage.output_dir = str(tmp_path / "output")
    config.storage.cache_dir = str(tmp_path / "cache")

    vp.video_id = "test_vid"
    vp.config = config
    vp.gpu_id = None
    vp.force = force
    vp.video_index = 0
    vp.total_videos = 1
    vp.logger = logging.getLogger("test.pipeline")
    vp.db = database
    vp.video = database.get_video("test_vid")
    vp.output_dir = tmp_path / "output"
    vp._progress_tracker = None
    vp._passthrough_stages = set()
    vp._config_backup = None
    vp._downloader = None
    vp._asr = None
    vp._ffmpeg = None
    vp._playlist_id = None
    vp._prompt_backup = None

    # 进度回调记录
    vp._log = []
    def _cb(msg):
        vp._log.append(msg)
    vp.progress_callback = _cb
    vp._default_progress_callback = _cb

    # Mock 所有 _run_* 方法为返回 True
    for step in DEFAULT_STAGE_SEQUENCE:
        setattr(vp, f"_run_{step.value}", MagicMock(return_value=True))

    return vp, database


def _make_real_vp(
    tmp_path,
    video_id="test_vid",
    *,
    config=None,
    playlist_metadata=None,
    playlist_id=None,
    video_metadata=None,
):
    """构造真实初始化的 VideoProcessor，用于验证 config 隔离契约。"""
    from vat.pipeline.executor import VideoProcessor
    from vat.config import load_config

    db_path = str(tmp_path / "real.db")
    database = Database(db_path)

    video = Video(
        id=video_id,
        source_type=SourceType.YOUTUBE,
        source_url=f"https://youtube.com/watch?v={video_id}",
        title=f"Video {video_id}",
        output_dir=str(tmp_path / video_id),
        metadata=video_metadata or {},
    )
    database.add_video(video)
    for step in DEFAULT_STAGE_SEQUENCE:
        database.add_task(Task(video_id=video_id, step=step, status=TaskStatus.PENDING))

    if playlist_id:
        database.add_playlist(
            Playlist(
                id=playlist_id,
                title=f"Playlist {playlist_id}",
                source_url=f"https://youtube.com/playlist?list={playlist_id}",
                metadata=playlist_metadata or {},
            )
        )
        database.add_video_to_playlist(video_id, playlist_id, playlist_index=1)

    if config is None:
        config = load_config()
    config.storage.database_path = db_path
    config.storage.output_dir = str(tmp_path / "outputs")
    config.storage.cache_dir = str(tmp_path / "cache")
    # Test doubles often write non-media sentinel bytes; quality-gate tests
    # opt in explicitly below instead of making unrelated stage contracts
    # depend on ffprobe availability.
    config.downloader.youtube.min_height = 0

    processor = VideoProcessor(video_id=video_id, config=config, playlist_id=playlist_id)
    processor.progress_callback = lambda _msg: None
    processor._default_progress_callback = processor.progress_callback
    return processor, database, config


class TestProcessOrchestration:
    """VideoProcessor.process() 调度逻辑（mock _run_* 验证编排行为）"""

    def test_all_pending_steps_executed(self, tmp_path):
        """steps=None 时，执行所有 pending 步骤"""
        vp, db = _make_vp(tmp_path)
        result = vp.process(steps=None)
        assert result is True
        # 所有 7 个步骤都被调用
        for step in DEFAULT_STAGE_SEQUENCE:
            getattr(vp, f"_run_{step.value}").assert_called_once()
        # DB 中所有步骤都标记为 COMPLETED
        for step in DEFAULT_STAGE_SEQUENCE:
            task = db.get_task("test_vid", step)
            assert task.status == TaskStatus.COMPLETED, f"{step} 应为 COMPLETED"

    def test_skip_completed_steps(self, tmp_path):
        """force=False 时，跳过已完成步骤"""
        vp, db = _make_vp(tmp_path)
        # 预先标记 download 和 whisper 为完成
        db.update_task_status("test_vid", TaskStep.DOWNLOAD, TaskStatus.COMPLETED)
        db.update_task_status("test_vid", TaskStep.WHISPER, TaskStatus.COMPLETED)

        result = vp.process(steps=None)
        assert result is True
        # download 和 whisper 不应被调用（已跳过）
        vp._run_download.assert_not_called()
        vp._run_whisper.assert_not_called()
        # 其余步骤应被调用
        vp._run_split.assert_called_once()
        vp._run_translate.assert_called_once()

    def test_force_re_executes_completed(self, tmp_path):
        """force=True 时，重新执行已完成步骤"""
        vp, db = _make_vp(tmp_path, force=True)
        db.update_task_status("test_vid", TaskStep.DOWNLOAD, TaskStatus.COMPLETED)

        result = vp.process(steps=['download', 'whisper'])
        assert result is True
        # force 模式下 download 应被重新执行
        vp._run_download.assert_called_once()
        vp._run_whisper.assert_called_once()

    def test_direct_processor_force_invalidates_downstream_tasks(self, tmp_path):
        vp, db = _make_vp(tmp_path, force=True)
        for step in DEFAULT_STAGE_SEQUENCE:
            db.update_task_status("test_vid", step, TaskStatus.COMPLETED)
        vp._run_split = MagicMock(return_value=True)

        assert vp.process(steps=[TaskStep.SPLIT.value]) is True
        assert db.is_step_satisfied("test_vid", TaskStep.OPTIMIZE) is False
        assert db.is_step_satisfied("test_vid", TaskStep.TRANSLATE) is False

    def test_failure_stops_pipeline(self, tmp_path):
        """某步骤失败后应停止后续步骤"""
        vp, db = _make_vp(tmp_path)
        # whisper 返回 False（失败）
        vp._run_whisper = MagicMock(return_value=False)

        result = vp.process(steps=None)
        assert result is False
        # download 成功，whisper 失败
        vp._run_download.assert_called_once()
        vp._run_whisper.assert_called_once()
        # split 不应被调用（因 whisper 失败后 break）
        vp._run_split.assert_not_called()
        # whisper 在 DB 中应标记为 FAILED
        task = db.get_task("test_vid", TaskStep.WHISPER)
        assert task.status == TaskStatus.FAILED

    def test_pipeline_error_marks_failed(self, tmp_path):
        """PipelineError 异常应标记步骤为 FAILED 并停止"""
        from vat.pipeline.exceptions import ASRError
        vp, db = _make_vp(tmp_path)
        vp._run_whisper = MagicMock(side_effect=ASRError("模型加载失败"))

        result = vp.process(steps=None)
        assert result is False
        task = db.get_task("test_vid", TaskStep.WHISPER)
        assert task.status == TaskStatus.FAILED
        assert "ASRError" in task.error_message
        # 后续步骤不执行
        vp._run_split.assert_not_called()

    def test_generic_exception_marks_failed(self, tmp_path):
        """非 PipelineError 异常也应标记为 FAILED"""
        vp, db = _make_vp(tmp_path)
        vp._run_download = MagicMock(side_effect=RuntimeError("磁盘满了"))

        result = vp.process(steps=None)
        assert result is False
        task = db.get_task("test_vid", TaskStep.DOWNLOAD)
        assert task.status == TaskStatus.FAILED
        assert "RuntimeError" in task.error_message

    def test_stage_group_expansion(self, tmp_path):
        """传入阶段组名 'asr' 应展开为 whisper + split"""
        vp, db = _make_vp(tmp_path)
        result = vp.process(steps=['asr'])
        assert result is True
        vp._run_whisper.assert_called_once()
        vp._run_split.assert_called_once()
        # download 不应被调用（不在展开结果中，且不在 gap 范围内）
        vp._run_download.assert_not_called()

    def test_explicit_steps_only(self, tmp_path):
        """只传入 download 和 embed 时，仅可直通阶段标记为 skipped。"""
        vp, db = _make_vp(tmp_path)
        result = vp.process(steps=['download', 'embed'])
        assert result is True
        # download 和 embed 必须被调用
        vp._run_download.assert_called_once()
        vp._run_embed.assert_called_once()
        # 中间阶段也被执行；仅 split/optimize/translate 属于真正直通
        vp._run_whisper.assert_called_once()
        assert db.get_task("test_vid", TaskStep.DOWNLOAD).status == TaskStatus.COMPLETED
        assert db.get_task("test_vid", TaskStep.WHISPER).status == TaskStatus.COMPLETED
        assert db.get_task("test_vid", TaskStep.SPLIT).status == TaskStatus.SKIPPED
        assert db.get_task("test_vid", TaskStep.OPTIMIZE).status == TaskStatus.SKIPPED
        assert db.get_task("test_vid", TaskStep.TRANSLATE).status == TaskStatus.SKIPPED
        assert db.get_task("test_vid", TaskStep.EMBED).status == TaskStatus.COMPLETED

    def test_unavailable_video_skips_all(self, tmp_path):
        """不可用视频应跳过所有处理，标记全部 skipped。"""
        vp, db = _make_vp(tmp_path, video_metadata={"unavailable": True})
        result = vp.process(steps=None)
        assert result is True
        # 所有 _run_* 不应被调用
        for step in DEFAULT_STAGE_SEQUENCE:
            getattr(vp, f"_run_{step.value}").assert_not_called()
            task = db.get_task("test_vid", step)
            assert task.status == TaskStatus.SKIPPED

    def test_empty_pending_returns_true(self, tmp_path):
        """所有步骤已完成时应直接返回 True"""
        vp, db = _make_vp(tmp_path)
        for step in DEFAULT_STAGE_SEQUENCE:
            db.update_task_status("test_vid", step, TaskStatus.COMPLETED)
        result = vp.process(steps=None)
        assert result is True
        for step in DEFAULT_STAGE_SEQUENCE:
            getattr(vp, f"_run_{step.value}").assert_not_called()

    def test_running_status_set_before_execution(self, tmp_path):
        """执行步骤前应先将状态设为 RUNNING"""
        vp, db = _make_vp(tmp_path)
        statuses_during_run = []

        def capture_status():
            task = db.get_task("test_vid", TaskStep.DOWNLOAD)
            statuses_during_run.append(task.status)
            return True

        vp._run_download = MagicMock(side_effect=capture_status)
        vp.process(steps=['download'])
        # 在 _run_download 执行时，DB 中状态应该是 RUNNING
        assert statuses_during_run[0] == TaskStatus.RUNNING


class TestResolveStageGaps:
    """_resolve_stage_gaps 直通填充逻辑"""

    def _make_vp_for_gaps(self, tmp_path):
        vp, _ = _make_vp(tmp_path)
        return vp

    def test_contiguous_no_gaps(self, tmp_path):
        vp = self._make_vp_for_gaps(tmp_path)
        result = vp._resolve_stage_gaps(['download', 'whisper', 'split'])
        assert result == ['download', 'whisper', 'split']
        assert vp._passthrough_stages == set()

    def test_noncontiguous_fills_gaps(self, tmp_path):
        vp = self._make_vp_for_gaps(tmp_path)
        result = vp._resolve_stage_gaps(['whisper', 'embed'])
        # 应填充 whisper -> split -> optimize -> translate -> embed
        assert 'split' in result
        assert 'optimize' in result
        assert 'translate' in result
        assert {'split', 'optimize', 'translate'} == vp._passthrough_stages

    def test_single_step_no_gap(self, tmp_path):
        vp = self._make_vp_for_gaps(tmp_path)
        result = vp._resolve_stage_gaps(['whisper'])
        assert result == ['whisper']
        assert vp._passthrough_stages == set()

    def test_empty_input(self, tmp_path):
        vp = self._make_vp_for_gaps(tmp_path)
        assert vp._resolve_stage_gaps([]) == []


class TestPassthroughConfigBackupRestore:
    """直通模式 config 备份与恢复"""

    def test_config_restored_after_process(self, tmp_path):
        """process() 结束后 config 应恢复到原始值"""
        vp, _ = _make_vp(tmp_path)
        original_split_enable = vp.config.asr.split.enable
        original_skip_translate = vp.config.translator.skip_translate

        # 执行包含直通的步骤序列
        vp.process(steps=['whisper', 'embed'])

        # config 应被恢复
        assert vp.config.asr.split.enable == original_split_enable
        assert vp.config.translator.skip_translate == original_skip_translate

    def test_config_restored_even_on_failure(self, tmp_path):
        """即使步骤失败，config 也应恢复"""
        vp, _ = _make_vp(tmp_path)
        original_split_enable = vp.config.asr.split.enable
        vp._run_embed = MagicMock(side_effect=RuntimeError("boom"))

        vp.process(steps=['whisper', 'embed'])

        assert vp.config.asr.split.enable == original_split_enable

    def test_restore_passthrough_config_recovers_original_flags(self, tmp_path):
        vp, _ = _make_vp(tmp_path)
        original = (
            vp.config.asr.split.enable,
            vp.config.translator.llm.optimize.enable,
            vp.config.translator.skip_translate,
        )

        vp._set_passthrough_config({"split", "optimize", "translate"})

        assert vp.config.asr.split.enable is False
        assert vp.config.translator.llm.optimize.enable is False
        assert vp.config.translator.skip_translate is True

        vp._restore_passthrough_config()

        assert (
            vp.config.asr.split.enable,
            vp.config.translator.llm.optimize.enable,
            vp.config.translator.skip_translate,
        ) == original


class TestPassthroughExecutionSemantics:
    def test_non_passthrough_gap_stage_is_recorded_completed_for_download_split(self, tmp_path):
        vp, db = _make_vp(tmp_path)

        result = vp.process(steps=["download", "split"])

        assert result is True
        assert "whisper" not in vp._passthrough_stages
        assert db.get_task("test_vid", TaskStep.WHISPER).status == TaskStatus.COMPLETED
        assert db.get_task("test_vid", TaskStep.SPLIT).status == TaskStatus.COMPLETED

    def test_non_passthrough_gap_stage_is_recorded_completed_for_translate_upload(self, tmp_path):
        vp, db = _make_vp(tmp_path)

        result = vp.process(steps=["translate", "upload"])

        assert result is True
        assert "embed" not in vp._passthrough_stages
        assert db.get_task("test_vid", TaskStep.EMBED).status == TaskStatus.COMPLETED
        assert db.get_task("test_vid", TaskStep.UPLOAD).status == TaskStatus.COMPLETED


class TestNoSpeechEmbedOutput:
    @pytest.mark.parametrize("gpu_id", [None, 0])
    def test_single_video_keeps_strict_single_encoder_path(self, tmp_path, monkeypatch, gpu_id):
        processor, _, _ = _make_real_vp(tmp_path)
        processor.config.embedder.use_gpu = True
        processor.config.embedder.embed_mode = "hard"
        processor.total_videos = 1
        processor.gpu_id = gpu_id
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        source = processor.output_dir / "original.mp4"
        source.write_bytes(b"source-video")
        (processor.output_dir / "translated.ass").write_text("subtitle", encoding="utf-8")
        monkeypatch.setattr(processor, "_is_no_speech", lambda: False)
        captured = []

        def single_pass(**kwargs):
            captured.append(kwargs)
            kwargs["output_path"].write_bytes(b"single-pass-output")
            return True

        monkeypatch.setattr(processor.ffmpeg, "embed_subtitle_hard", single_pass)
        monkeypatch.setattr(processor.ffmpeg, "embed_subtitle_hard_chunked", lambda **kw: pytest.fail("must not chunk"))

        assert processor._run_embed() is True
        assert len(captured) == 1
        assert captured[0]["video_path"] == source
        assert captured[0]["gpu_device"] == ("auto" if gpu_id is None else f"cuda:{gpu_id}")
        assert ".embed.part." in captured[0]["output_path"].name
        assert (processor.output_dir / "final.mp4").read_bytes() == b"single-pass-output"

    def test_no_speech_copy_uses_configured_container(self, tmp_path):
        from vat.pipeline.exceptions import EmbedError

        processor, _, _ = _make_real_vp(
            tmp_path,
            video_metadata={"no_speech": True},
        )
        processor.config.embedder.output_container = "mkv"
        source = processor.output_dir / "original.webm"
        source.write_bytes(b"webm-content")

        assert processor._run_embed() is True
        assert (processor.output_dir / "final.mkv").read_bytes() == b"webm-content"
        assert not (processor.output_dir / "final.mp4").exists()

        source.unlink()
        with pytest.raises(EmbedError, match="缺少原始视频"):
            processor._run_embed()

    def test_embed_rejects_success_without_nonempty_output(self, tmp_path):
        from vat.pipeline.exceptions import EmbedError

        processor, _, _ = _make_real_vp(tmp_path)
        source = processor.output_dir / "original.mp4"
        source.write_bytes(b"source")
        (processor.output_dir / "translated.ass").write_text("ass", encoding="utf-8")
        processor.config.embedder.embed_mode = "soft"

        class _FakeFFmpeg:
            def embed_subtitle_soft(self, **kwargs):
                return True

        processor._ffmpeg = _FakeFFmpeg()
        with pytest.raises(EmbedError, match="输出文件为空"):
            processor._run_embed()

    def test_embed_failure_does_not_replace_existing_final_or_leave_part(self, tmp_path):
        from vat.pipeline.exceptions import EmbedError

        processor, _, _ = _make_real_vp(tmp_path)
        source = processor.output_dir / "original.mp4"
        final = processor.output_dir / "final.mp4"
        source.write_bytes(b"source")
        final.write_bytes(b"previous-final")
        (processor.output_dir / "translated.ass").write_text("ass", encoding="utf-8")

        class _FailingFFmpeg:
            def embed_subtitle_hard(self, **kwargs):
                kwargs["output_path"].write_bytes(b"partial-new-output")
                return False

        processor._ffmpeg = _FailingFFmpeg()
        with pytest.raises(EmbedError, match="字幕嵌入失败"):
            processor._run_embed()

        assert final.read_bytes() == b"previous-final"
        assert not list(processor.output_dir.glob(".*.embed.part.*"))


class TestTranslationPublication:
    @pytest.mark.parametrize("mode", ["success", "empty", "ass_error"])
    def test_validate_before_replacing_translated_subtitles(self, tmp_path, monkeypatch, mode):
        from vat.asr import ASRData, ASRDataSeg
        from vat.pipeline.exceptions import TranslateError

        processor, _, _ = _make_real_vp(tmp_path)
        source = ASRData([ASRDataSeg("source", 0, 1000)])
        source.save(str(processor.output_dir / "original.srt"))
        old_srt = processor.output_dir / "translated.srt"
        old_ass = processor.output_dir / "translated.ass"
        old_srt.write_text("previous srt", encoding="utf-8")
        old_ass.write_text("previous ass", encoding="utf-8")
        translated = ASRData([]) if mode == "empty" else source
        processor._create_translator = MagicMock(
            return_value=MagicMock(translate_subtitle=MagicMock(return_value=translated))
        )
        processor._get_scene_prompt = MagicMock(return_value="")
        processor._save_stage_model_info = MagicMock()
        monkeypatch.setattr("vat.asr.subtitle.get_subtitle_style", lambda *args, **kwargs: None)
        save = ASRData.save

        def controlled_save(data, path, **kwargs):
            if mode == "ass_error" and Path(path).suffix == ".ass":
                raise RuntimeError("ASS generation failed")
            return save(data, path, **kwargs)

        monkeypatch.setattr(ASRData, "save", controlled_save)
        if mode == "success":
            assert processor._run_translate() is True
            assert len(ASRData.from_subtitle_file(str(old_srt))) == 1
            assert len(ASRData.from_subtitle_file(str(old_ass))) > 0
        else:
            with pytest.raises(TranslateError):
                processor._run_translate()
            assert old_srt.read_text(encoding="utf-8") == "previous srt"
            assert old_ass.read_text(encoding="utf-8") == "previous ass"
        assert not list(processor.output_dir.glob(".translate-*"))


class TestConfigIsolationContracts:
    """VideoProcessor 不应污染调用方共享配置。"""

    def test_video_processor_copies_config_on_init(self, tmp_path):
        from vat.config import load_config

        shared_config = load_config()
        original_skip_translate = shared_config.translator.skip_translate
        original_split_enable = shared_config.asr.split.enable

        processor, _, _ = _make_real_vp(tmp_path, config=shared_config)
        processor._set_passthrough_config({"split", "translate"})

        assert shared_config.translator.skip_translate == original_skip_translate
        assert shared_config.asr.split.enable == original_split_enable

    def test_playlist_prompts_restored_on_unavailable_early_return(self, tmp_path):
        from vat.config import load_config

        shared_config = load_config()
        original_translate_prompt = copy.deepcopy(shared_config.translator.llm.custom_prompt)
        original_optimize_prompt = copy.deepcopy(shared_config.translator.llm.optimize.custom_prompt)

        processor, database, _ = _make_real_vp(
            tmp_path,
            config=shared_config,
            playlist_id="PL_PROMPT",
            playlist_metadata={
                "custom_prompt_translate": "fubuki",
                "custom_prompt_optimize": "fubuki",
            },
            video_metadata={"unavailable": True},
        )

        result = processor.process(steps=["download"])

        assert result is True
        assert shared_config.translator.llm.custom_prompt == original_translate_prompt
        assert shared_config.translator.llm.optimize.custom_prompt == original_optimize_prompt
        for step in DEFAULT_STAGE_SEQUENCE:
            task = database.get_task("test_vid", step)
            assert task.status == TaskStatus.SKIPPED

    def test_playlist_prompts_restored_when_no_steps_to_run(self, tmp_path):
        from vat.config import load_config

        shared_config = load_config()
        original_translate_prompt = copy.deepcopy(shared_config.translator.llm.custom_prompt)
        original_optimize_prompt = copy.deepcopy(shared_config.translator.llm.optimize.custom_prompt)

        processor, database, _ = _make_real_vp(
            tmp_path,
            config=shared_config,
            playlist_id="PL_DONE",
            playlist_metadata={
                "custom_prompt_translate": "fubuki",
                "custom_prompt_optimize": "fubuki",
            },
        )

        for step in DEFAULT_STAGE_SEQUENCE:
            database.update_task_status("test_vid", step, TaskStatus.COMPLETED)

        result = processor.process(steps=None)

        assert result is True
        assert shared_config.translator.llm.custom_prompt == original_translate_prompt
        assert shared_config.translator.llm.optimize.custom_prompt == original_optimize_prompt


class TestPlaylistPromptAutoApply:
    def test_auto_apply_playlist_prompts_for_single_playlist(self, tmp_path):
        processor, _, _ = _make_real_vp(
            tmp_path,
            playlist_id="PL_SINGLE",
            playlist_metadata={
                "custom_prompt_translate": "fubuki",
                "custom_prompt_optimize": "fubuki",
            },
        )
        original_translate = processor.config.translator.llm.custom_prompt
        original_optimize = processor.config.translator.llm.optimize.custom_prompt

        processor._playlist_id = None
        processor._auto_apply_playlist_prompts()

        assert processor._prompt_backup is not None
        assert processor._prompt_backup["translate_custom_prompt"] == original_translate
        assert processor._prompt_backup["optimize_custom_prompt"] == original_optimize

    def test_auto_apply_playlist_prompts_skips_when_video_has_multiple_playlists(self, tmp_path):
        processor, database, _ = _make_real_vp(
            tmp_path,
            playlist_id="PL_A",
            playlist_metadata={"custom_prompt_translate": "fubuki"},
        )
        database.add_playlist(
            Playlist(
                id="PL_B",
                title="Playlist B",
                source_url="https://youtube.com/playlist?list=PL_B",
                metadata={"custom_prompt_translate": "other"},
            )
        )
        database.add_video_to_playlist("test_vid", "PL_B", playlist_index=2)
        original_translate_prompt = processor.config.translator.llm.custom_prompt

        processor._playlist_id = None
        processor._auto_apply_playlist_prompts()

        assert processor._prompt_backup is None
        assert processor.config.translator.llm.custom_prompt == original_translate_prompt

    def test_restore_playlist_prompts_recovers_original_values(self, tmp_path):
        processor, _, _ = _make_real_vp(
            tmp_path,
            playlist_id="PL_RESTORE",
            playlist_metadata={
                "custom_prompt_translate": "fubuki",
                "custom_prompt_optimize": "fubuki",
            },
        )
        original_translate = processor.config.translator.llm.custom_prompt
        original_optimize = processor.config.translator.llm.optimize.custom_prompt

        processor._playlist_id = None
        processor._auto_apply_playlist_prompts()
        processor._restore_playlist_prompts()

        assert processor.config.translator.llm.custom_prompt == original_translate
        assert processor.config.translator.llm.optimize.custom_prompt == original_optimize


class TestVideoMetadataHelpers:
    def test_is_no_speech_reads_flag_from_latest_video_metadata(self, tmp_path):
        processor, database, _ = _make_real_vp(
            tmp_path,
            video_metadata={"no_speech": False},
        )
        database.update_video("test_vid", metadata={"no_speech": True})

        assert processor._is_no_speech() is True

    def test_set_no_speech_flag_merges_latest_metadata(self, tmp_path):
        processor, database, _ = _make_real_vp(
            tmp_path,
            video_metadata={"no_speech": True, "vocal_separation_used": True},
        )

        processor._set_no_speech_flag(False)

        metadata = database.get_video("test_vid").metadata
        assert "no_speech" not in metadata
        assert metadata["vocal_separation_used"] is True

    def test_force_embed_refreshes_existing_no_speech_final(self, tmp_path):
        """强制重跑无人声嵌入时不能继续上传旧的 final.mp4。"""
        processor, database, _ = _make_real_vp(
            tmp_path,
            video_metadata={"no_speech": True},
        )
        processor.force = True
        processor.output_dir.mkdir(parents=True, exist_ok=True)
        original = processor.output_dir / "original.mp4"
        final = processor.output_dir / "final.mp4"
        original.write_bytes(b"new-source")
        final.write_bytes(b"old-output")
        processor.progress_callback = lambda _message: None

        assert processor._run_embed() is True
        assert final.read_bytes() == b"new-source"

    def test_is_shorts_video_detects_shorts_playlist_suffix(self, tmp_path):
        processor, database, _ = _make_real_vp(
            tmp_path,
            playlist_id="PL_REGULAR",
        )
        database.add_playlist(
            Playlist(
                id="UC_demo-shorts",
                title="Shorts",
                source_url="https://youtube.com/@demo/shorts",
            )
        )
        database.add_video_to_playlist("test_vid", "UC_demo-shorts", playlist_index=2)

        assert processor._is_shorts_video() is True


class TestExecuteStepDispatch:
    """_execute_step 步骤分发"""

    def test_all_steps_dispatched_correctly(self, tmp_path):
        """每个 TaskStep 都分发到对应的 _run_* 方法"""
        vp, _ = _make_vp(tmp_path)
        for step in DEFAULT_STAGE_SEQUENCE:
            mock_fn = getattr(vp, f"_run_{step.value}")
            mock_fn.reset_mock()
            vp._execute_step(step)
            mock_fn.assert_called_once()

    def test_unknown_step_raises(self, tmp_path):
        """未知 TaskStep 应抛出 ValueError"""
        vp, _ = _make_vp(tmp_path)
        # 构造一个不在 handlers 中的 step（通过 mock TaskStep）
        fake_step = MagicMock()
        fake_step.value = "nonexistent"
        with pytest.raises(ValueError, match="未知步骤"):
            vp._execute_step(fake_step)


class TestSplitStageContracts:
    def test_split_forwards_chunk_concurrency_and_caches_it(self, tmp_path, monkeypatch):
        from vat.asr import ASRData, ASRDataSeg

        processor, database, _ = _make_real_vp(tmp_path)
        processor.config.asr.split.enable = True
        processor.config.asr.split.enable_chunking = True
        processor.config.asr.split.chunk_min_threshold = 1
        processor.config.asr.split.chunk_concurrency = 4
        processor.config.is_stage_llm_available = lambda _stage: True
        processor.config.get_stage_llm_credentials = lambda _stage: {
            "model": "split-model",
            "api_key": "split-key",
            "base_url": "https://llm.example/v1",
            "reasoning_effort": "low",
        }
        raw_srt = processor.output_dir / "original_raw.srt"
        ASRData([ASRDataSeg("甲", 0, 100)]).save(str(raw_srt))
        captured = {}

        class _FakeChunkedSplitter:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def split(self, asr_data, progress_callback=None):
                return asr_data

        import importlib
        chunked_split_module = importlib.import_module("vat.asr.chunked_split")
        monkeypatch.setattr(chunked_split_module, "ChunkedSplitter", _FakeChunkedSplitter)

        assert processor._run_split() is True
        assert captured["chunk_concurrency"] == 4 and captured["reasoning_effort"] == "low"
        cache = database.get_video("test_vid").metadata
        assert cache["stage_models"]["split"]["model"] == "split-model"
        from vat.utils.cache_metadata import CacheMetadata
        split_snapshot = CacheMetadata.load(processor.output_dir).substeps["split"]
        assert split_snapshot.config_snapshot["chunk_concurrency"] == 4


class TestDownloadStageContracts:
    def test_run_download_rejects_lower_result_when_higher_stream_was_visible(self, tmp_path, monkeypatch):
        from vat.pipeline.exceptions import DownloadError

        processor, _, _ = _make_real_vp(tmp_path)
        video_file = processor.output_dir / "video.mp4"
        video_file.write_bytes(b"00")

        class _FakeDownloader:
            guaranteed_fields = {"title"}

            def download(self, source_url, output_dir, **kwargs):
                return {
                    "video_path": str(video_file),
                    "title": "title",
                    "metadata": {"duration": 120, "available_max_height": 1080},
                    "subtitles": {},
                }

        processor._downloader = _FakeDownloader()
        monkeypatch.setattr("subprocess.check_output", lambda *args, **kwargs: "360\n")
        with pytest.raises(DownloadError, match="最高质量"):
            processor._run_download()

    def test_cache_input_fingerprint_changes_when_upstream_media_changes(self, tmp_path):
        processor, _, _ = _make_real_vp(tmp_path)
        processor.output_dir.mkdir(parents=True, exist_ok=True)
        source = processor.output_dir / "original.mp4"
        source.write_bytes(b"first")
        first = processor._with_cache_input_fingerprint("whisper", {"model": "x"})
        source.write_bytes(b"second-source")
        second = processor._with_cache_input_fingerprint("whisper", {"model": "x"})

        assert first["_input_fingerprint"] != second["_input_fingerprint"]

    def test_split_enabled_without_llm_fails_instead_of_pretending_completed(self, tmp_path):
        processor, _, _ = _make_real_vp(tmp_path)
        processor.output_dir.mkdir(parents=True, exist_ok=True)
        from vat.asr import ASRData, ASRDataSeg
        ASRData([ASRDataSeg("原文", 0, 1000)]).save(
            str(processor.output_dir / "original_raw.srt")
        )
        processor.config.asr.split.enable = True
        processor.config.is_stage_llm_available = lambda _stage: False
        from vat.pipeline.exceptions import ASRError
        with pytest.raises(ASRError, match="LLM 配置不完整"):
            processor._run_split()

    def test_download_publishes_current_source_over_stale_original(self, tmp_path):
        processor, _, _ = _make_real_vp(tmp_path)
        processor.config.downloader.youtube.min_height = 0
        processor.config.downloader.youtube.require_best_quality = False
        processor.output_dir.mkdir(parents=True, exist_ok=True)
        stale = processor.output_dir / "original.mp4"
        stale.write_bytes(b"old")
        current = processor.output_dir / "downloaded.webm"
        current.write_bytes(b"new")

        class _FakeDownloader:
            guaranteed_fields = {"title"}

            def download(self, source_url, output_dir, **kwargs):
                return {
                    "video_path": str(current),
                    "title": "title",
                    "metadata": {"duration": 0},
                    "subtitles": {},
                }

        processor._downloader = _FakeDownloader()
        processor._download_thumbnail = lambda *_args, **_kwargs: None
        assert processor._run_download() is True
        assert (processor.output_dir / "original.webm").read_bytes() == b"new"
        assert not stale.exists()

    def test_finished_but_unpublished_download_does_not_block_retries(self, tmp_path):
        """下载完、还没搬进存储就断电：完整文件要重新下载，没下完的分片留着续传。"""
        processor, _, _ = _make_real_vp(tmp_path)
        processor.config.downloader.youtube.min_height = 0
        processor.config.downloader.youtube.require_best_quality = False
        work = tmp_path / "local" / "v"
        work.mkdir(parents=True)
        for name in ("abc.mp4", "abc.f399.mp4", "abc.f251.webm.part"):
            (work / name).write_bytes(b"old")
        processor.storage = SimpleNamespace(
            download_dir=lambda _id: work,
            publish=lambda source, target, _progress=None: Path(source).replace(target))
        seen = []

        class _FakeDownloader:
            guaranteed_fields = {"title"}

            def download(self, _url, output_dir, **_kwargs):
                seen.extend(sorted(path.name for path in output_dir.iterdir()))
                (output_dir / "abc.mp4").write_bytes(b"new")
                return {"video_path": str(output_dir / "abc.mp4"), "title": "t", "metadata": {"duration": 0}, "subtitles": {}}

        processor._downloader = _FakeDownloader()
        processor._download_thumbnail = lambda *_args, **_kwargs: None
        assert processor._run_download() is True
        assert seen == ["abc.f251.webm.part", "abc.f399.mp4"]
        assert (processor.output_dir / "original.mp4").read_bytes() == b"new"

    def test_run_download_rejects_media_shorter_than_source_metadata(self, tmp_path, monkeypatch):
        from vat.pipeline.exceptions import DownloadError

        processor, _, _ = _make_real_vp(tmp_path)
        processor.config.downloader.youtube.min_height = 0
        video_file = processor.output_dir / "video.mp4"
        video_file.write_bytes(b"00")

        class _FakeDownloader:
            guaranteed_fields = {"title"}

            def download(self, source_url, output_dir, **kwargs):
                return {
                    "video_path": str(video_file),
                    "title": "title",
                    "metadata": {"duration": 120},
                    "subtitles": {},
                }

            @staticmethod
            def probe_video_metadata(path):
                return {"duration": 60}

        processor._downloader = _FakeDownloader()
        with pytest.raises(DownloadError, match="时长过短"):
            processor._run_download()

    def test_run_download_short_video_uses_relative_duration_tolerance(self, tmp_path):
        from vat.pipeline.exceptions import DownloadError

        processor, _, _ = _make_real_vp(tmp_path)
        processor.config.downloader.youtube.min_height = 0
        processor.config.downloader.youtube.duration_tolerance_seconds = 30
        video_file = processor.output_dir / "video.mp4"
        video_file.write_bytes(b"00")

        class _FakeDownloader:
            guaranteed_fields = {"title"}

            def download(self, source_url, output_dir, **kwargs):
                return {
                    "video_path": str(video_file),
                    "title": "title",
                    "metadata": {"duration": 20},
                    "subtitles": {},
                }

            @staticmethod
            def probe_video_metadata(path):
                return {"duration": 1}

        processor._downloader = _FakeDownloader()
        with pytest.raises(DownloadError, match="时长过短"):
            processor._run_download()

    def test_run_download_rejects_resolution_below_configured_floor(self, tmp_path, monkeypatch):
        from vat.pipeline.exceptions import DownloadError

        processor, _, _ = _make_real_vp(tmp_path)
        processor.config.downloader.youtube.min_height = 720
        video_file = processor.output_dir / "video.mp4"
        video_file.write_bytes(b"00")

        class _FakeDownloader:
            guaranteed_fields = {"title"}

            def download(self, source_url, output_dir, **kwargs):
                return {
                    "video_path": str(video_file),
                    "title": "title",
                    "metadata": {"duration": 120},
                    "subtitles": {},
                }

        processor._downloader = _FakeDownloader()
        monkeypatch.setattr("subprocess.check_output", lambda *args, **kwargs: "360\n")
        with pytest.raises(DownloadError, match="分辨率过低"):
            processor._run_download()

    def test_run_download_fails_when_guaranteed_field_missing(self, tmp_path, monkeypatch):
        from vat.pipeline.exceptions import DownloadError

        processor, _, _ = _make_real_vp(tmp_path)
        video_file = processor.output_dir / "video.mp4"
        video_file.write_bytes(b"00")

        class _FakeDownloader:
            guaranteed_fields = {"title"}

            def download(self, source_url, output_dir, **kwargs):
                return {
                    "video_path": str(video_file),
                    "title": "",
                    "metadata": {"duration": 120},
                    "subtitles": {},
                }

        processor._downloader = _FakeDownloader()
        monkeypatch.setattr(processor, "_download_thumbnail", lambda *_args, **_kwargs: None)

        with pytest.raises(DownloadError, match="数据契约违反"):
            processor._run_download()

    def test_run_download_sets_manual_subtitle_source_when_manual_target_sub_exists(self, tmp_path, monkeypatch):
        processor, db, _ = _make_real_vp(tmp_path)
        video_file = processor.output_dir / "video.mp4"
        sub_file = processor.output_dir / "ja.vtt"
        video_file.write_bytes(b"00")
        sub_file.write_text("WEBVTT", encoding="utf-8")

        class _FakeDownloader:
            guaranteed_fields = {"title", "duration"}

            def download(self, source_url, output_dir, **kwargs):
                return {
                    "video_path": str(video_file),
                    "title": "视频标题",
                    "metadata": {
                        "duration": 120,
                        "available_subtitles": ["ja"],
                        "available_auto_subtitles": [],
                        "uploader": "频道",
                    },
                    "subtitles": {"ja": sub_file},
                }

        monkeypatch.setattr(processor, "_download_thumbnail", lambda *_args, **_kwargs: None)
        monkeypatch.setattr("vat.llm.scene_identifier.SceneIdentifier", lambda *args, **kwargs: MagicMock(detect_scene=lambda title, description: {
            "scene_id": "chatting", "scene_name": "闲聊", "auto_detected": True,
        }))
        monkeypatch.setattr("vat.llm.video_info_translator.VideoInfoTranslator", lambda *args, **kwargs: MagicMock(translate=lambda **_kw: SimpleNamespace(
            to_dict=lambda: {"title_translated": "翻译标题"},
            recommended_tid_name="日常",
        )))
        processor._downloader = _FakeDownloader()

        assert processor._run_download() is True
        video = db.get_video("test_vid")
        assert video.metadata["subtitle_source"] == "manual"
        assert video.metadata["manual_subtitle_path"] == str(sub_file)

    def test_run_download_sets_auto_subtitle_source_when_only_auto_sub_available(self, tmp_path, monkeypatch):
        processor, db, _ = _make_real_vp(tmp_path)
        video_file = processor.output_dir / "video.mp4"
        video_file.write_bytes(b"00")

        class _FakeDownloader:
            guaranteed_fields = {"title", "duration"}

            def download(self, source_url, output_dir, **kwargs):
                return {
                    "video_path": str(video_file),
                    "title": "视频标题",
                    "metadata": {
                        "duration": 120,
                        "available_subtitles": [],
                        "available_auto_subtitles": ["ja"],
                        "uploader": "频道",
                    },
                    "subtitles": {},
                }

        monkeypatch.setattr(processor, "_download_thumbnail", lambda *_args, **_kwargs: None)
        monkeypatch.setattr("vat.llm.scene_identifier.SceneIdentifier", lambda *args, **kwargs: MagicMock(detect_scene=lambda title, description: {
            "scene_id": "chatting", "scene_name": "闲聊", "auto_detected": True,
        }))
        monkeypatch.setattr("vat.llm.video_info_translator.VideoInfoTranslator", lambda *args, **kwargs: MagicMock(translate=lambda **_kw: SimpleNamespace(
            to_dict=lambda: {"title_translated": "翻译标题"},
            recommended_tid_name="日常",
        )))
        processor._downloader = _FakeDownloader()

        assert processor._run_download() is True
        video = db.get_video("test_vid")
        assert video.metadata["subtitle_source"] == "auto"

    def test_run_download_reuses_existing_translated_video_info_when_not_forced(self, tmp_path, monkeypatch):
        processor, db, _ = _make_real_vp(tmp_path)
        db.update_video("test_vid", metadata={"translated": {"title_translated": "旧翻译"}})
        processor.video = db.get_video("test_vid")
        video_file = processor.output_dir / "video.mp4"
        video_file.write_bytes(b"00")

        class _FakeDownloader:
            guaranteed_fields = {"title", "duration"}

            def download(self, source_url, output_dir, **kwargs):
                return {
                    "video_path": str(video_file),
                    "title": "视频标题",
                    "metadata": {"duration": 120, "uploader": "频道"},
                    "subtitles": {},
                }

        monkeypatch.setattr(processor, "_download_thumbnail", lambda *_args, **_kwargs: None)
        monkeypatch.setattr("vat.llm.scene_identifier.SceneIdentifier", lambda *args, **kwargs: MagicMock(detect_scene=lambda title, description: {
            "scene_id": "chatting", "scene_name": "闲聊", "auto_detected": True,
        }))
        monkeypatch.setattr(
            "vat.llm.video_info_translator.VideoInfoTranslator",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not create translator")),
        )
        processor._downloader = _FakeDownloader()

        assert processor._run_download() is True
        video = db.get_video("test_vid")
        assert video.metadata["translated"] == {"title_translated": "旧翻译"}

    def test_download_thumbnail_uses_downloader_proxy_lane(self, tmp_path, monkeypatch):
        """封面请求必须和视频下载共用 downloader 代理，而不是 LLM lane。"""
        from types import SimpleNamespace
        import requests
        from vat.pipeline.executor import VideoProcessor

        processor = VideoProcessor.__new__(VideoProcessor)
        processor.output_dir = tmp_path
        processor.config = SimpleNamespace(get_stage_proxy=MagicMock(return_value="http://video:7890"))
        processor.progress_callback = MagicMock()
        processor.logger = MagicMock()

        captured = {}

        def fake_get(url, **kwargs):
            captured.update(kwargs)
            raise requests.RequestException("offline test")

        monkeypatch.setattr(requests, "get", fake_get)
        processor._download_thumbnail("https://img.example/maxresdefault.jpg")

        processor.config.get_stage_proxy.assert_called_once_with("downloader")
        assert captured["proxies"] == {
            "http": "http://video:7890",
            "https": "http://video:7890",
        }

    def test_upload_fails_fast_when_template_requires_missing_translation(self, tmp_path):
        processor, _db, config = _make_real_vp(tmp_path, video_metadata={"uploader": "频道"})
        (processor.output_dir / "final.mp4").write_bytes(b"video")
        cookie_file = tmp_path / "bilibili.json"
        cookie_file.write_text("{}", encoding="utf-8")
        processor.config.uploader.bilibili.cookies_file = str(cookie_file)

        from vat.pipeline.exceptions import UploadError

        with pytest.raises(UploadError, match="视频信息翻译标题"):
            processor._run_upload()

    def test_upload_prefers_configured_final_container(self, tmp_path, monkeypatch):
        """旧 final.mp4 不能覆盖当前配置生成的 final.mkv。"""
        processor, _db, config = _make_real_vp(
            tmp_path,
            video_metadata={
                "uploader": "频道",
                "translated": {
                    "title_translated": "可上传标题",
                    "description_translated": "可上传简介",
                },
            },
        )
        processor.config.embedder.output_container = "mkv"
        processor.config.uploader.bilibili.cookies_file = str(tmp_path / "bilibili.json")
        processor.config.uploader.bilibili.auto_cover = False
        processor.config.uploader.bilibili.season_id = None
        (tmp_path / "bilibili.json").write_text("{}", encoding="utf-8")
        (processor.output_dir / "final.mp4").write_bytes(b"stale-mp4")
        (processor.output_dir / "final.mkv").write_bytes(b"current-mkv")
        observed = {}

        class _Uploader:
            def __init__(self, **kwargs):
                pass

            def upload(self, **kwargs):
                observed["video_path"] = Path(kwargs["video_path"])
                return SimpleNamespace(success=True, bvid="BV1test", aid=123, error="")

        monkeypatch.setattr("vat.uploaders.bilibili.BILIUP_AVAILABLE", True)
        monkeypatch.setattr("vat.uploaders.bilibili.BilibiliUploader", _Uploader)

        assert processor._run_upload() is True
        assert observed["video_path"].name == "final.mkv"

    def test_upload_blocks_duplicate_when_previous_submission_is_ambiguous(self, tmp_path):
        """同一文件的未确认投稿不能自动重复提交。"""
        processor, db, config = _make_real_vp(
            tmp_path,
            video_metadata={
                "uploader": "频道",
                "translated": {
                    "title_translated": "可上传标题",
                    "description_translated": "可上传简介",
                },
            },
        )
        processor.config.uploader.bilibili.cookies_file = str(tmp_path / "bilibili.json")
        processor.config.uploader.bilibili.auto_cover = False
        (tmp_path / "bilibili.json").write_text("{}", encoding="utf-8")
        final = processor.output_dir / "final.mp4"
        final.write_bytes(b"video")
        stat = final.stat()
        db.update_video(
            "test_vid",
            metadata={
                **(db.get_video("test_vid").metadata or {}),
                "bilibili_ops": {
                    "upload": {
                        "state": "ambiguous",
                        "final_path": str(final),
                        "final_size": stat.st_size,
                        "final_mtime_ns": stat.st_mtime_ns,
                    }
                },
            },
        )

        from vat.pipeline.exceptions import UploadError

        with pytest.raises(UploadError, match="阻止重复投稿"):
            processor._run_upload()

    def test_upload_cleans_temp_cover_when_uploader_raises(self, tmp_path, monkeypatch):
        """上传异常时不能遗留 /tmp/cover_* 临时文件。"""
        processor, _db, config = _make_real_vp(
            tmp_path,
            video_metadata={
                "uploader": "频道",
                "thumbnail": "https://img.example/thumb.jpg",
                "translated": {
                    "title_translated": "可上传标题",
                    "description_translated": "可上传简介",
                },
            },
        )
        (processor.output_dir / "final.mp4").write_bytes(b"video")
        cookie_file = tmp_path / "bilibili.json"
        cookie_file.write_text("{}", encoding="utf-8")
        processor.config.uploader.bilibili.cookies_file = str(cookie_file)

        from PIL import Image
        import io
        import requests

        image_buffer = io.BytesIO()
        Image.new("RGB", (1, 1), color="white").save(image_buffer, format="JPEG")

        class _Response:
            content = image_buffer.getvalue()

            def raise_for_status(self):
                return None

        monkeypatch.setattr(requests, "get", lambda *args, **kwargs: _Response())
        observed = {}

        class _FailingUploader:
            def __init__(self, **kwargs):
                pass

            def upload(self, **kwargs):
                observed["cover_path"] = Path(kwargs["cover_path"])
                raise RuntimeError("simulated upload failure")

        monkeypatch.setattr("vat.uploaders.bilibili.BILIUP_AVAILABLE", True)
        monkeypatch.setattr("vat.uploaders.bilibili.BilibiliUploader", _FailingUploader)

        from vat.pipeline.exceptions import UploadError

        with pytest.raises(UploadError, match="上传异常"):
            processor._run_upload()

        assert observed["cover_path"].exists() is False


# ==================== Scheduler download_delay mock 测试 ====================

class TestSchedulerDownloadDelay:
    """SingleGPUScheduler 视频间延迟"""

    @pytest.fixture(autouse=True)
    def mock_scheduler_gpu_visibility(self, monkeypatch):
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
        monkeypatch.setattr('vat.utils.gpu.get_gpu_uuid', lambda gpu_id: f'GPU-{gpu_id}')
        monkeypatch.setattr('vat.utils.gpu._assert_cuda_driver_uninitialized', lambda: None)
        monkeypatch.setattr('vat.utils.gpu.get_visible_gpu_ids', lambda: [0, 2])

    @patch('vat.pipeline.scheduler.run_video_batch')
    def test_single_gpu_scheduler_delegates_to_shared_batch_runner(self, mock_run_batch, tmp_path):
        from vat.pipeline.scheduler import SingleGPUScheduler
        from vat.config import load_config

        config = load_config()
        config.storage.database_path = str(tmp_path / "test.db")
        scheduler = SingleGPUScheduler(config, gpu_id=2)

        scheduler.run(["v1", "v2"], steps=["whisper"], force=True)

        mock_run_batch.assert_called_once()
        kwargs = mock_run_batch.call_args.kwargs
        assert kwargs["video_ids"] == ["v1", "v2"]
        assert kwargs["steps"] == ["whisper"]
        assert kwargs["force"] is True
        assert kwargs["gpu_id"] == 2

    @patch('vat.pipeline.scheduler.VideoProcessor')
    @patch('time.sleep')
    def test_delay_between_videos(self, mock_sleep, MockVP, tmp_path):
        """多视频处理时应在视频间插入延迟"""
        from vat.pipeline.scheduler import SingleGPUScheduler
        from vat.config import load_config

        config = load_config()
        config.storage.database_path = str(tmp_path / "test.db")
        db = Database(config.storage.database_path)

        # 添加测试视频
        for vid in ["v1", "v2", "v3"]:
            db.add_video(Video(id=vid, source_type=SourceType.YOUTUBE,
                               source_url=f"https://youtube.com/watch?v={vid}"))

        # Mock VideoProcessor 实例
        mock_instance = MagicMock()
        mock_instance.process.return_value = True
        MockVP.return_value = mock_instance

        scheduler = SingleGPUScheduler(config, gpu_id=0)
        config.downloader.youtube.download_delay = 5

        scheduler.run(["v1", "v2", "v3"])

        # VideoProcessor 应被实例化 3 次
        assert MockVP.call_count == 3
        # sleep 应被调用 2 次（第 2、3 个视频前）
        assert mock_sleep.call_count == 2
        mock_sleep.assert_called_with(5)

    @patch('vat.pipeline.scheduler.VideoProcessor')
    @patch('time.sleep')
    def test_no_delay_when_zero(self, mock_sleep, MockVP, tmp_path):
        """download_delay=0 时不应有延迟"""
        from vat.pipeline.scheduler import SingleGPUScheduler
        from vat.config import load_config

        config = load_config()
        config.storage.database_path = str(tmp_path / "test.db")
        db = Database(config.storage.database_path)

        for vid in ["v1", "v2"]:
            db.add_video(Video(id=vid, source_type=SourceType.YOUTUBE,
                               source_url=f"https://youtube.com/watch?v={vid}"))

        mock_instance = MagicMock()
        mock_instance.process.return_value = True
        MockVP.return_value = mock_instance

        scheduler = SingleGPUScheduler(config, gpu_id=0)
        config.downloader.youtube.download_delay = 0

        scheduler.run(["v1", "v2"])

        mock_sleep.assert_not_called()

    @patch('vat.pipeline.scheduler.VideoProcessor')
    @patch('time.sleep')
    def test_single_video_no_delay(self, mock_sleep, MockVP, tmp_path):
        """单视频时不应有延迟"""
        from vat.pipeline.scheduler import SingleGPUScheduler
        from vat.config import load_config

        config = load_config()
        config.storage.database_path = str(tmp_path / "test.db")
        db = Database(config.storage.database_path)

        db.add_video(Video(id="v1", source_type=SourceType.YOUTUBE,
                           source_url="https://youtube.com/watch?v=v1"))

        mock_instance = MagicMock()
        mock_instance.process.return_value = True
        MockVP.return_value = mock_instance

        scheduler = SingleGPUScheduler(config, gpu_id=0)
        config.downloader.youtube.download_delay = 30

        scheduler.run(["v1"])

        mock_sleep.assert_not_called()
