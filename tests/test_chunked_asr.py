import os
import queue
import threading
from types import SimpleNamespace

import pytest

import vat.asr.chunked_asr as chunked_asr_module
import vat.asr.model_source as model_source_module
import vat.asr.whisper_wrapper as whisper_wrapper_module

from vat.asr.chunked_asr import ChunkedASR, _load_model_with_memory_check
from vat.asr.whisper_wrapper import WhisperASR
from vat.utils.hardware import AsrPlan


class _FakeLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def debug(self, *args, **kwargs):
        pass


def test_load_model_with_memory_check_reports_network_or_cache_guidance(monkeypatch):
    class FakeWhisperASR:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def _ensure_model_loaded(self):
            raise RuntimeError("ConnectError: [Errno 104] Connection reset by peer")

    monkeypatch.setattr("vat.utils.gpu.check_gpu_free_memory", lambda gpu_id, min_free_memory_mb: True)
    monkeypatch.setattr(whisper_wrapper_module, "WhisperASR", FakeWhisperASR)

    with pytest.raises(RuntimeError, match="首次 ASR 需要可用网络下载 Whisper 模型"):
        _load_model_with_memory_check(
            gpu_id=0,
            whisper_kwargs={
                "model_name": "large-v3",
                "download_root": "/tmp/isolated-models",
            },
            min_free_memory_mb=8000,
            worker_logger=_FakeLogger(),
        )


def test_asr_chunks_multiprocess_fails_fast_on_worker_model_init_error(monkeypatch, tmp_path):
    class FakeQueue:
        def __init__(self):
            self.items = []

        def put(self, item):
            self.items.append(item)

        def get(self, timeout=None):
            if not self.items:
                raise queue.Empty
            return self.items.pop(0)

    class FakeProcess:
        def __init__(self, target, args, name):
            self.args = args
            self.name = name
            self._alive = False

        def start(self):
            result_queue = self.args[2]
            result_queue.put({
                "chunk_idx": -1,
                "segments": [],
                "error": "Whisper 模型加载失败（model=large-v3）。首次 ASR 需要可用网络下载 Whisper 模型，或预先将模型缓存放到 /tmp/isolated-models。",
                "fatal": True,
                "gpu_id": 0,
            })

        def is_alive(self):
            return self._alive

        def join(self, timeout=None):
            return None

        def terminate(self):
            return None

        def kill(self):
            return None

        def close(self):
            return None

    class FakeContext:
        def Queue(self):
            return FakeQueue()

        def Process(self, target, args, name):
            return FakeProcess(target, args, name)

    whisper_instance = SimpleNamespace(
        min_free_memory_mb=8000,
        model_name="large-v3",
        compute_type="float32",
        language="ja",
        vad_filter=False,
        beam_size=5,
        download_root="/tmp/isolated-models",
        word_timestamps=True,
        condition_on_previous_text=False,
        temperature=[0.0],
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        initial_prompt="",
        repetition_penalty=1.0,
        hallucination_silence_threshold=2,
        vad_threshold=0.02,
        vad_min_speech_duration_ms=30,
        vad_max_speech_duration_s=9999.0,
        vad_min_silence_duration_ms=20,
        vad_speech_pad_ms=5000,
        chunk_length_sec=600,
        chunk_overlap_sec=10,
        use_pipeline=False,
        enable_diarization=False,
        enable_punctuation=False,
        pipeline_batch_size=8,
        pipeline_chunk_length=30,
        num_speakers=1,
        min_speakers=1,
        max_speakers=2,
    )

    audio_path = tmp_path / "demo.mp3"
    audio_path.write_bytes(b"fake-audio")
    chunked = ChunkedASR(
        asr_class=object,
        audio_path=str(audio_path),
        asr_kwargs={"whisper_asr": whisper_instance, "language": "ja"},
        chunk_length=600,
        chunk_overlap=10,
        chunk_concurrency=1,
    )

    monkeypatch.setattr(chunked_asr_module.multiprocessing, "get_context", lambda method: FakeContext())
    monkeypatch.setattr(chunked_asr_module, "_get_visible_gpu_ids", lambda: [0])
    monkeypatch.setattr(chunked_asr_module, "_select_worker_gpu_ids", lambda ids, minimum: ids)

    with pytest.raises(RuntimeError, match="首次 ASR 需要可用网络下载 Whisper 模型"):
        chunked._asr_chunks_multiprocess(
            chunks=[(b"fake", 0)],
            callback=None,
            gpu_count=1,
        )


def test_asr_chunks_multiprocess_preflights_hf_connectivity_when_cache_missing(monkeypatch, tmp_path):
    whisper_instance = SimpleNamespace(
        min_free_memory_mb=8000,
        model_name="large-v3",
        compute_type="float32",
        language="ja",
        vad_filter=False,
        beam_size=5,
        download_root="/tmp/isolated-models",
        word_timestamps=True,
        condition_on_previous_text=False,
        temperature=[0.0],
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        initial_prompt="",
        repetition_penalty=1.0,
        hallucination_silence_threshold=2,
        vad_threshold=0.02,
        vad_min_speech_duration_ms=30,
        vad_max_speech_duration_s=9999.0,
        vad_min_silence_duration_ms=20,
        vad_speech_pad_ms=5000,
        chunk_length_sec=600,
        chunk_overlap_sec=10,
        use_pipeline=False,
        enable_diarization=False,
        enable_punctuation=False,
        pipeline_batch_size=8,
        pipeline_chunk_length=30,
        num_speakers=1,
        min_speakers=1,
        max_speakers=2,
    )

    audio_path = tmp_path / "demo.mp3"
    audio_path.write_bytes(b"fake-audio")
    chunked = ChunkedASR(
        asr_class=object,
        audio_path=str(audio_path),
        asr_kwargs={"whisper_asr": whisper_instance, "language": "ja"},
        chunk_length=600,
        chunk_overlap=10,
        chunk_concurrency=1,
    )

    monkeypatch.setattr(model_source_module, "ensure_whisper_model_source_available", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Whisper 模型加载失败（model=large-v3）。首次 ASR 需要可用网络下载 Whisper 模型，或预先将模型缓存放到 /tmp/isolated-models。原始错误: RuntimeError: 无法连接 HuggingFace，且本地模型缓存不存在")))
    monkeypatch.setattr(
        chunked_asr_module.multiprocessing,
        "get_context",
        lambda method: (_ for _ in ()).throw(AssertionError("不应在 preflight 失败时启动 worker")),
    )

    with pytest.raises(RuntimeError, match="本地模型缓存不存在"):
        chunked._asr_chunks_multiprocess(
            chunks=[(b"fake", 0)],
            callback=None,
            gpu_count=1,
        )


def test_whisper_model_load_preflights_single_gpu_path(monkeypatch):
    asr = WhisperASR.__new__(WhisperASR)
    asr.model_name = "large-v3"
    asr._plan_lock = threading.Lock()
    asr._use_plan(AsrPlan("cpu", "float32"))
    asr.download_root = "/tmp/isolated-models"
    asr.gpu_id = None
    asr.model = None

    monkeypatch.setattr(
        whisper_wrapper_module,
        "ensure_whisper_model_source_available",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("Whisper 模型加载失败（model=large-v3）。首次 ASR 需要可用网络下载 Whisper 模型，或预先将模型缓存放到 /tmp/isolated-models。原始错误: RuntimeError: 无法连接 HuggingFace，且本地模型缓存不存在")
        ),
    )
    monkeypatch.setattr(
        whisper_wrapper_module,
        "WhisperModel",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("preflight 失败时不应尝试加载 WhisperModel")),
    )

    with pytest.raises(RuntimeError, match="首次 ASR 需要可用网络下载 Whisper 模型"):
        asr._load_faster_whisper_model()


def test_has_local_whisper_cache_checks_required_files(monkeypatch, tmp_path):
    cache_dir = tmp_path / "whisper"
    cache_dir.mkdir()
    (cache_dir / "model.bin").write_text("x", encoding="utf-8")

    assert model_source_module.has_local_whisper_cache("large-v3", str(cache_dir)) is False

    (cache_dir / "config.json").write_text("{}", encoding="utf-8")
    assert model_source_module.has_local_whisper_cache("large-v3", str(cache_dir)) is True


def test_has_local_whisper_cache_accepts_hf_cache_layout_under_download_root(tmp_path):
    cache_dir = tmp_path / "whisper-cache"
    snapshot_dir = cache_dir / "models--Systran--faster-whisper-large-v3" / "snapshots" / "abc123"
    snapshot_dir.mkdir(parents=True)
    (snapshot_dir / "model.bin").write_text("x", encoding="utf-8")
    (snapshot_dir / "config.json").write_text("{}", encoding="utf-8")

    assert model_source_module.has_local_whisper_cache("large-v3", str(cache_dir)) is True


def test_has_local_whisper_cache_treats_cached_no_exist_as_missing(monkeypatch):
    from huggingface_hub.file_download import _CACHED_NO_EXIST

    calls = []

    def fake_try_to_load_from_cache(repo_id, filename, cache_dir=None, revision=None, repo_type=None):
        calls.append((repo_id, filename))
        return _CACHED_NO_EXIST

    monkeypatch.setattr(
        "huggingface_hub.file_download.try_to_load_from_cache",
        fake_try_to_load_from_cache,
    )

    assert model_source_module.has_local_whisper_cache("large-v3", None) is False
    assert calls == [("Systran/faster-whisper-large-v3", "model.bin")]


def test_available_gpu_count_honors_cuda_visible_devices(monkeypatch):
    from vat.asr import chunked_asr

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(
        "vat.utils.gpu.get_visible_gpu_ids", lambda: [2],
    )
    assert chunked_asr._get_available_gpu_count() == 1


def test_available_gpu_count_counts_visible_device_list(monkeypatch):
    from vat.asr import chunked_asr

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setattr("vat.utils.gpu.get_visible_gpu_ids", lambda: [2, 3])
    assert chunked_asr._get_available_gpu_count() == 2


def test_visible_gpu_ids_preserve_physical_scheduler_assignments(monkeypatch):
    """Worker creation must use the physical IDs resolved from visibility."""
    from vat.asr import chunked_asr

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setattr("vat.utils.gpu.get_visible_gpu_ids", lambda: [2, 3])
    assert chunked_asr._get_visible_gpu_ids() == [2, 3]


def test_gpu_worker_masks_physical_assignment_by_uuid(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-parent")
    monkeypatch.setattr("vat.utils.gpu.get_gpu_uuid", lambda gpu_id: f"GPU-physical-{gpu_id}")
    monkeypatch.setattr('vat.utils.gpu._assert_cuda_driver_uninitialized', lambda: None)
    masks = []

    def fake_load(gpu_id, kwargs, minimum, logger):
        masks.append((gpu_id, os.environ["CUDA_VISIBLE_DEVICES"]))
        return object()

    monkeypatch.setattr(chunked_asr_module, "_load_model_with_memory_check", fake_load)
    monkeypatch.setattr(chunked_asr_module, "_cleanup_cuda", lambda *args: None)
    chunks = queue.Queue()
    chunks.put(None)
    results = queue.Queue()

    chunked_asr_module._gpu_worker_loop(2, chunks, results, {}, "ja", 8000)

    assert masks == [(2, "GPU-physical-2")]
    assert results.empty()


def test_gpu_worker_reports_unhealthy_assignment_as_fatal(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-parent")

    def fail_uuid(gpu_id):
        raise RuntimeError("GPU 1 不存在或不可用")

    monkeypatch.setattr("vat.utils.gpu.get_gpu_uuid", fail_uuid)
    monkeypatch.setattr(chunked_asr_module, "_cleanup_cuda", lambda *args: None)
    chunks = queue.Queue()
    results = queue.Queue()

    chunked_asr_module._gpu_worker_loop(1, chunks, results, {}, "ja", 8000)

    result = results.get_nowait()
    assert result["fatal"] is True
    assert result["gpu_id"] == 1
    assert "不可用" in result["error"]


def test_gpu_worker_gives_up_card_after_oom(monkeypatch):
    chunks = queue.Queue()
    chunks.put((0, "chunk.wav", 0))
    results = queue.Queue()

    class FakeModel:
        def asr_audio(self, path, language):
            raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr("vat.utils.gpu.set_cuda_visible_devices", lambda gpu_id: None)
    monkeypatch.setattr(chunked_asr_module, "_load_model_with_memory_check", lambda *args: FakeModel())
    monkeypatch.setattr(chunked_asr_module, "_cleanup_cuda", lambda *args: None)

    chunked_asr_module._gpu_worker_loop(2, chunks, results, {}, "ja", 8000)

    assert chunks.get_nowait() == (0, "chunk.wav", 1)
    assert results.get_nowait() == {"released": True, "gpu_id": 2}
    assert results.empty()

    chunks.put((0, "chunk.wav", chunked_asr_module._OOM_MAX_RETRIES))
    chunked_asr_module._gpu_worker_loop(2, chunks, results, {}, "ja", 8000)
    assert chunks.empty()
    assert "OOM" in results.get_nowait()["error"]
    assert results.get_nowait() == {"released": True, "gpu_id": 2}


def test_gpu_worker_gives_up_card_that_stays_full(monkeypatch):
    results = queue.Queue()
    waits = []
    monkeypatch.setattr("vat.utils.gpu.set_cuda_visible_devices", lambda gpu_id: None)
    monkeypatch.setattr("vat.utils.gpu.check_gpu_free_memory", lambda gpu_id, minimum: False)
    monkeypatch.setattr(chunked_asr_module.time, "sleep", waits.append)

    chunked_asr_module._gpu_worker_loop(2, queue.Queue(), results, {}, "ja", 8000)

    assert sum(waits) == chunked_asr_module._BUSY_GPU_WAIT_SEC
    assert results.get_nowait() == {"released": True, "gpu_id": 2}


def test_gpu_worker_gives_up_card_taken_while_loading(monkeypatch):
    """检查时显存够，加载时已被别的程序占走：换一张卡，不能让整个识别失败。"""
    from vat.asr import whisper_wrapper
    results = queue.Queue()

    class NoRoom:
        def __init__(self, **_options):
            pass

        def _ensure_model_loaded(self):
            raise RuntimeError(whisper_wrapper.format_whisper_model_load_error(
                "large-v3", "/models", RuntimeError("CUDA failed with error out of memory")))

    monkeypatch.setattr("vat.utils.gpu.set_cuda_visible_devices", lambda gpu_id: None)
    monkeypatch.setattr("vat.utils.gpu.check_gpu_free_memory", lambda gpu_id, minimum: True)
    monkeypatch.setattr(whisper_wrapper, "WhisperASR", NoRoom)

    monkeypatch.setattr(chunked_asr_module.time, "sleep", lambda _seconds: None)

    chunked_asr_module._gpu_worker_loop(2, queue.Queue(), results, {}, "ja", 8000)

    released = results.get_nowait()
    assert released["released"] and released["gpu_id"] == 2 and "out of memory" in released["load_error"]
    assert results.empty()


def _run_chunks(monkeypatch, tmp_path, process):
    """用假的识别进程跑一段音频的多卡识别。"""
    monkeypatch.setattr(chunked_asr_module.multiprocessing, "get_context",
                        lambda method: SimpleNamespace(Queue=queue.Queue, Process=process))
    monkeypatch.setattr(chunked_asr_module, "_get_visible_gpu_ids", lambda: [0])
    monkeypatch.setattr(chunked_asr_module, "_select_worker_gpu_ids", lambda ids, minimum: list(ids))
    monkeypatch.setattr("vat.asr.model_source.ensure_whisper_model_source_available", lambda *a, **k: None)
    monkeypatch.setattr(ChunkedASR, "_extract_whisper_init_kwargs", lambda self, whisper: {})
    audio = tmp_path / "demo.mp3"
    audio.write_bytes(b"fake")
    chunked = ChunkedASR(asr_class=object, audio_path=str(audio), chunk_length=600, chunk_overlap=10,
                         asr_kwargs={"whisper_asr": SimpleNamespace(min_free_memory_mb=8000, language="ja"), "language": "ja"})
    return chunked._asr_chunks_multiprocess([(b"fake", 0)], None, 1)


def test_model_that_never_fits_is_reported_instead_of_trying_forever(monkeypatch, tmp_path):
    started = []

    class NeverFits:
        name = "worker"

        def __init__(self, target, args, name):
            self.args = args

        def start(self):
            started.append(self.args[0])
            self.args[2].put({"released": True, "gpu_id": self.args[0], "load_error": "CUDA out of memory"})

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

        close = terminate = kill = lambda self: None

    with pytest.raises(RuntimeError, match="out of memory"):
        _run_chunks(monkeypatch, tmp_path, NeverFits)
    assert len(started) == chunked_asr_module._LOAD_OOM_MAX


def test_multiprocess_moves_to_the_freest_card_when_a_worker_gives_up(monkeypatch, tmp_path):
    started, closed = [], []

    class FakeProcess:
        name = "worker"

        def __init__(self, target, args, name):
            self.args = args

        def start(self):
            gpu_id, _, results = self.args[:3]
            started.append(gpu_id)
            if len(started) <= 3:
                results.put({"released": True, "gpu_id": gpu_id})
            else:
                results.put({"chunk_idx": 0, "error": None,
                             "segments": [{"text": "続き", "start_time": 0, "end_time": 1000}]})

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

        def close(self):
            closed.append(self.args[0])

        def terminate(self):
            raise AssertionError("已经退出的进程不需要强制结束")

        kill = terminate

    monkeypatch.setattr(chunked_asr_module.multiprocessing, "get_context",
                        lambda method: SimpleNamespace(Queue=queue.Queue, Process=FakeProcess))
    monkeypatch.setattr(chunked_asr_module, "_get_visible_gpu_ids", lambda: [0, 1, 2])
    # 每次让出后重新挑最空的卡；都在忙时还是同一张，继续等
    freest = iter([1, 2, 2, 0])

    def select(ids, minimum):
        assert ids == [0, 1, 2]  # 让出的卡可以再用
        gpu_id = next(freest)
        return [gpu_id] + [other for other in ids if other != gpu_id]

    monkeypatch.setattr(chunked_asr_module, "_select_worker_gpu_ids", select)
    monkeypatch.setattr("vat.asr.model_source.ensure_whisper_model_source_available", lambda *a, **k: None)
    monkeypatch.setattr(ChunkedASR, "_extract_whisper_init_kwargs", lambda self, whisper: {})
    audio = tmp_path / "demo.mp3"
    audio.write_bytes(b"fake")
    chunked = ChunkedASR(asr_class=object, audio_path=str(audio), chunk_length=600, chunk_overlap=10,
                         asr_kwargs={"whisper_asr": SimpleNamespace(min_free_memory_mb=8000, language="ja"), "language": "ja"})

    results = chunked._asr_chunks_multiprocess([(b"fake", 0)], None, 3)

    assert started == closed == [1, 2, 2, 0]
    assert results[0].segments[0].text == "続き"


def test_whisper_model_load_maps_physical_index_to_cuda_index(monkeypatch):
    asr = WhisperASR.__new__(WhisperASR)
    asr.model_name = "test-gpu-map"
    asr._plan_lock = threading.Lock()
    asr._use_plan(AsrPlan("cuda", "float16"))
    asr.download_root = None
    asr.gpu_id = 2
    asr.model = None
    calls = []
    monkeypatch.setattr(WhisperASR, "_model_cache", {})
    monkeypatch.setattr(whisper_wrapper_module, "get_cuda_device_index", lambda gpu_id: 1)
    monkeypatch.setattr(whisper_wrapper_module, "ensure_whisper_model_source_available", lambda *args, **kwargs: None)

    def fake_model(name, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(whisper_wrapper_module, "WhisperModel", fake_model)

    asr._load_faster_whisper_model()

    assert calls[0]["device_index"] == 1
    assert asr.gpu_id == 2
    assert ("test-gpu-map", "cuda", 1, "float16", None) in WhisperASR._model_cache


def test_visible_gpu_ids_support_uuid_masks_before_spawning_workers(monkeypatch):
    from vat.asr import chunked_asr

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc,GPU-def")
    monkeypatch.setattr("vat.utils.gpu.get_visible_gpu_ids", lambda: [2, 3])

    assert chunked_asr._get_visible_gpu_ids() == [2, 3]


def test_worker_gpu_selection_skips_occupied_cards(monkeypatch):
    from vat.asr import chunked_asr

    monkeypatch.setattr(
        "vat.utils.gpu.check_gpu_free_memory",
        lambda gpu_id, _minimum: gpu_id != 1,
    )
    cards = [SimpleNamespace(index=index, memory_free_mb=free) for index, free in ((0, 9000), (1, 500), (2, 20000))]
    monkeypatch.setattr("vat.utils.gpu.get_available_gpus", lambda: cards)
    assert chunked_asr._select_worker_gpu_ids([0, 1, 2], 8000) == [2, 0]


def test_worker_gpu_selection_keeps_all_when_probe_is_unavailable(monkeypatch):
    from vat.asr import chunked_asr

    def fail_probe(*_args, **_kwargs):
        raise RuntimeError("NVML unavailable")

    monkeypatch.setattr("vat.utils.gpu.check_gpu_free_memory", fail_probe)
    assert chunked_asr._select_worker_gpu_ids([0, 1], 8000) == [0, 1]


def test_whisper_duration_probe_fails_fast_on_ffprobe_error(monkeypatch, tmp_path):
    from vat.asr.whisper_wrapper import WhisperASR

    asr = WhisperASR.__new__(WhisperASR)
    monkeypatch.setattr(
        "vat.asr.whisper_wrapper.subprocess.run",
        lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError("ffprobe missing")),
    )

    with pytest.raises(RuntimeError, match="无法读取音频时长"):
        asr._get_audio_duration(tmp_path / "audio.wav")


def test_explicit_cpu_asr_does_not_require_gpu_detection(monkeypatch, tmp_path):
    from vat.asr.whisper_wrapper import WhisperASR

    asr = WhisperASR.__new__(WhisperASR)
    asr.device = 'cpu'
    asr.enable_chunked = False
    asr.allow_cpu_fallback = False
    monkeypatch.setattr(asr, '_get_audio_duration', lambda _path: 2)
    monkeypatch.setattr('vat.asr.chunked_asr._get_available_gpu_count',
                        lambda: pytest.fail('explicit CPU must not query GPU'))
    expected = object()
    monkeypatch.setattr(asr, 'asr_audio', lambda *_args: expected)
    assert asr._asr_with_chunking(tmp_path / 'audio.wav') is expected
