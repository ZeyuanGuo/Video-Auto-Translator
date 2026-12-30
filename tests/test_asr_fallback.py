"""识别模型在显卡用不了时的自动回退，以及关闭回退时保持原行为。"""

import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from vat.asr import whisper_wrapper
from vat.asr.asr_data import ASRData, ASRDataSeg
from vat.asr.model_source import WhisperModelUnavailable, local_whisper_model_dir
from vat.asr.whisper_wrapper import WhisperASR
from vat.utils import gpu, hardware

GB = 1024
CARD = gpu.GPUInfo(0, "Test Card", 8 * GB, 1 * GB, 7 * GB, 0, "GPU-0")


def make_asr(**overrides):
    options = dict(
        model_name="tiny", device="auto", compute_type="float16", language="ja", vad_filter=False,
        beam_size=1, download_root=None, word_timestamps=False, condition_on_previous_text=False,
        temperature=[0.0], compression_ratio_threshold=2.4, log_prob_threshold=-1.0,
        no_speech_threshold=0.6, initial_prompt="", repetition_penalty=1.0,
        hallucination_silence_threshold=None, vad_threshold=0.5, vad_min_speech_duration_ms=100,
        vad_max_speech_duration_s=30.0, vad_min_silence_duration_ms=500, vad_speech_pad_ms=200,
        enable_chunked=True, chunk_length_sec=600, chunk_overlap_sec=10, chunk_concurrency=1,
        use_pipeline=False, enable_diarization=False, enable_punctuation=False,
        pipeline_batch_size=1, pipeline_chunk_length=30, num_speakers=None, min_speakers=None,
        max_speakers=None, allow_cpu_fallback=True, min_free_memory_mb=1000,
    )
    options.update(overrides)
    return WhisperASR(**options)


class FakeModel:
    """按 broken 里的设备和精度报显存不足，其余情况返回一句话。"""

    broken = set()
    loaded = []

    def __init__(self, name, device, compute_type, **kwargs):
        self.key = (device, compute_type)
        FakeModel.loaded.append(self.key)

    def transcribe(self, path, language=None, **kwargs):
        def segments():
            if self.key in FakeModel.broken:
                raise RuntimeError("CUDA failed with error out of memory")
            yield SimpleNamespace(text="こんにちは", start=0.0, end=2.0)
        return segments(), SimpleNamespace(language=language or "ja", language_probability=1.0, duration=4.0)


@pytest.fixture
def one_card(monkeypatch, tmp_path):
    FakeModel.broken, FakeModel.loaded = set(), []
    monkeypatch.setattr(whisper_wrapper, "WhisperModel", FakeModel)
    monkeypatch.setattr(whisper_wrapper, "ensure_whisper_model_source_available", lambda *a, **k: None)
    monkeypatch.setattr(whisper_wrapper, "get_cuda_device_index", lambda gpu_id: 0)
    monkeypatch.setattr(WhisperASR, "_model_cache", {})
    monkeypatch.setattr(gpu, "get_available_gpus", lambda: [CARD])
    monkeypatch.setattr(gpu, "get_visible_gpu_ids", lambda: [0])
    monkeypatch.setattr(hardware, "_supported_compute_types", lambda device: {"float16", "int8_float16", "int8", "float32"})
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    return audio


def test_out_of_memory_lowers_precision_then_uses_the_processor(one_card):
    FakeModel.broken = {("cuda", "float16"), ("cuda", "int8_float16"), ("cuda", "int8")}
    asr, messages = make_asr(), []
    result = asr.asr_audio(one_card, progress_callback=messages.append)
    assert [seg.text for seg in result.segments] == ["こんにちは"]
    assert FakeModel.loaded == [("cuda", "float16"), ("cuda", "int8_float16"), ("cuda", "int8"), ("cpu", "int8")]
    assert sum("已自动改用" in message for message in messages) == 3
    assert list(WhisperASR._model_cache) == [("tiny", "cpu", 0, "int8", None)]  # 失败的模型不再占用显存


def test_working_card_is_used_as_configured(one_card):
    make_asr().asr_audio(one_card)
    assert FakeModel.loaded == [("cuda", "float16")]


def test_failure_is_reported_when_fallback_is_off(one_card):
    FakeModel.broken = {("cuda", "float32")}
    asr = make_asr(allow_cpu_fallback=False, compute_type="float32")
    with pytest.raises(RuntimeError, match="out of memory"):
        asr.asr_audio(one_card)
    assert FakeModel.loaded == [("cuda", "float32")]


def test_unsupported_precision_is_skipped_on_old_cards(one_card, monkeypatch):
    monkeypatch.setattr(hardware, "_supported_compute_types", lambda device: {"float32", "int8"})
    make_asr().asr_audio(one_card)
    assert FakeModel.loaded == [("cuda", "int8")]


def test_missing_model_does_not_trigger_fallback(one_card, monkeypatch):
    def missing(*args, **kwargs):
        raise WhisperModelUnavailable("没有模型")
    monkeypatch.setattr(whisper_wrapper, "ensure_whisper_model_source_available", missing)
    with pytest.raises(WhisperModelUnavailable):
        make_asr().asr_audio(one_card)
    assert FakeModel.loaded == []


def test_parallel_parts_switch_together(one_card):
    FakeModel.broken = {("cuda", "float16")}
    asr, results = make_asr(), []
    threads = [threading.Thread(target=lambda: results.append(asr.asr_audio(one_card))) for _ in range(6)]
    [thread.start() for thread in threads]
    [thread.join(20) for thread in threads]
    assert len(results) == 6 and all(len(result.segments) == 1 for result in results)
    assert asr.plan == hardware.AsrPlan("cuda", "int8_float16")
    assert ("cpu", "int8") not in FakeModel.loaded


def test_model_loaded_for_an_abandoned_plan_is_dropped(one_card, monkeypatch):
    """加载 float16 的途中，并行的另一段已经换成 int8_float16：不能再把 float16 的模型放回去。"""
    asr = make_asr()
    first = asr.plan

    class SlowModel(FakeModel):
        def __init__(self, name, device, compute_type, **kwargs):
            super().__init__(name, device, compute_type, **kwargs)
            if compute_type == "float16":
                assert asr._switch_plan(first, RuntimeError("CUDA failed with error out of memory"))

    monkeypatch.setattr(whisper_wrapper, "WhisperModel", SlowModel)
    assert len(asr.asr_audio(one_card).segments) == 1
    assert asr.plan == hardware.AsrPlan("cuda", "int8_float16") and asr.model.key == ("cuda", "int8_float16")
    assert [key[3] for key in WhisperASR._model_cache] == ["int8_float16"]


@pytest.fixture
def no_card(monkeypatch):
    def missing(arguments):
        raise RuntimeError("nvidia-smi 不可用，无法检测 GPU")
    monkeypatch.setattr(gpu, "_run_nvidia_smi", missing)


@pytest.mark.parametrize("device", ["auto", "cuda", "cuda:0"])
def test_computer_without_card_uses_the_processor(no_card, device):
    asr = make_asr(device=device)
    assert (asr.device, asr.compute_type, asr.gpu_id) == ("cpu", "int8", None)
    with pytest.raises(RuntimeError):
        make_asr(device=device, allow_cpu_fallback=False)


def test_local_model_folder_needs_every_file(tmp_path):
    folder = tmp_path / "small"
    folder.mkdir()
    for name in ("model.bin", "config.json"):
        (folder / name).write_bytes(b"x")
    assert local_whisper_model_dir("small", str(tmp_path)) is None
    (folder / "tokenizer.json").write_bytes(b"x")
    assert local_whisper_model_dir("small", str(tmp_path)) == str(folder)
    assert local_whisper_model_dir("small", None) is None


def test_recommended_model_follows_the_card():
    small_card = gpu.GPUInfo(0, "GT 1030", 2 * GB, 0, 2 * GB, 0, "GPU-1")
    assert hardware.recommended_whisper_model(False, [CARD]) == "small"
    assert hardware.recommended_whisper_model(True, [small_card]) == "small"
    assert hardware.recommended_whisper_model(True, [small_card, CARD]) == "large-v3-turbo"


# 下面用真实模型和真实语音，只在给出文件时运行：
#   VAT_TEST_WHISPER_DIR=<放着 tiny/ 的目录>  VAT_TEST_SPEECH=<一段日语人声 wav>
MODELS, SPEECH = os.environ.get("VAT_TEST_WHISPER_DIR"), os.environ.get("VAT_TEST_SPEECH")
real = pytest.mark.skipif(not (MODELS and SPEECH), reason="没有给出真实模型和语音")


@real
def test_real_long_audio_on_processor_with_language_detection(no_card, tmp_path, monkeypatch):
    long_audio = tmp_path / "long.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-stream_loop", "30", "-i", SPEECH, "-t", "630",
                    "-ar", "16000", "-ac", "1", str(long_audio)], check=True)
    monkeypatch.setattr(WhisperASR, "_model_cache", {})
    asr = make_asr(download_root=MODELS, language="", chunk_length_sec=320, vad_filter=True)
    languages, original = [], WhisperASR._asr_with_faster_whisper
    monkeypatch.setattr(WhisperASR, "_asr_with_faster_whisper",
                        lambda self, path, language, callback: languages.append(language) or original(self, path, language, callback))
    messages = []
    result = asr._asr_with_chunking(long_audio, progress_callback=messages.append)
    assert languages == ["ja", "ja"]
    assert len(result.segments) > 20
    percents = [int(message.split("%")[0].removeprefix("已识别 ")) for message in messages if message.startswith("已识别")]
    assert percents == sorted(percents) and 30 < percents[len(percents) // 2] < 90


@real
def test_real_silence_does_not_crash(no_card, tmp_path, monkeypatch):
    silence = tmp_path / "silence.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "620", str(silence)], check=True)
    monkeypatch.setattr(WhisperASR, "_model_cache", {})
    asr = make_asr(download_root=MODELS, language="", vad_filter=True)
    assert asr._asr_with_chunking(silence).segments == []


@real
def test_real_trial_run():
    assert hardware.try_asr(str(Path(MODELS) / "tiny"), "cpu") == "int8"
    if hardware.nvidia_gpus() and os.environ.get("VAT_TEST_GPU"):
        assert hardware.try_asr(str(Path(MODELS) / "tiny"), "cuda") in hardware.GPU_COMPUTE_TYPES
