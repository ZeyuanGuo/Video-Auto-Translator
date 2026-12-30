"""压制在没有显卡、显卡中途失败时的自动回退。使用真实 ffmpeg 和真实字幕。"""

import shutil
import subprocess
from pathlib import Path

import pytest

from vat.embedder import ffmpeg_wrapper
from vat.embedder.ffmpeg_wrapper import FFmpegWrapper, _filter_value
from vat.media import probe_media_info

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="需要 ffmpeg")
RESOURCES = Path(ffmpeg_wrapper.__file__).resolve().parent.parent / "resources"
SRT = "1\n00:00:00,000 --> 00:00:02,000\n大家好，这是『引号』和%字幕\n"


def make_video(path: Path, size="1281x721", audio=("-c:a", "aac"), pix_fmt="yuv444p") -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=navy:s={size}:r=10:d=2",
         "-f", "lavfi", "-i", "sine=440:d=2", "-c:v", "libx264", "-pix_fmt", pix_fmt, *audio, "-shortest", str(path)],
        check=True,
    )
    return path


def bright_pixels(video: Path) -> int:
    """画面中接近白色的像素数，用来确认字幕真的压进了画面。"""
    frame = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", "1", "-i", str(video), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True,
    ).stdout
    return sum(value > 200 for value in frame)


@pytest.fixture
def no_card(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(FFmpegWrapper, "can_encode_on_gpu", lambda self, codec="h264": False)
    monkeypatch.setattr(ffmpeg_wrapper._nvenc_manager, "init",
                        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("没有显卡")))


@pytest.mark.parametrize("folder", ["普通目录", "O'Brien 的 [视频],a;b", "a:b%c"])
def test_processor_encoding_burns_subtitles_in_any_folder(no_card, tmp_path, folder):
    work = tmp_path / folder
    work.mkdir()
    video = make_video(work / "video.mp4")
    subtitle = work / "sub.srt"
    subtitle.write_text(SRT, encoding="utf-8")
    fonts = work / "fonts"
    fonts.symlink_to(RESOURCES / "fonts")
    from vat.asr import ASRData
    ass = work / "sub.ass"
    ASRData.from_subtitle_file(str(subtitle)).save(str(ass))
    progress = []
    for source in (subtitle, ass):
        output = work / f"out{source.suffix}.mp4"
        assert FFmpegWrapper().embed_subtitle_hard(
            video, source, output, allow_cpu_fallback=True, fonts_dir=str(fonts), subtitle_style="default",
            style_dir=str(RESOURCES / "subtitle_style"),
            progress_callback=lambda percent, message: progress.append(percent),
        )
        info = probe_media_info(output)
        assert info["video"]["codec"] == "h264" and (info["video"]["width"], info["video"]["height"]) == (1282, 722)
        assert info["audio"]["codec"] == "aac" and info["duration"] == pytest.approx(2, abs=0.2)
        assert bright_pixels(output) > 100
    assert progress[-1] == "100"


def test_audio_that_mp4_cannot_hold_is_converted(no_card, tmp_path):
    video = make_video(tmp_path / "old.avi", size="320x240", audio=("-c:a", "wmav2"), pix_fmt="yuv420p")
    subtitle = tmp_path / "sub.srt"
    subtitle.write_text(SRT, encoding="utf-8")
    output = tmp_path / "out.mp4"
    assert FFmpegWrapper().embed_subtitle_hard(video, subtitle, output, audio_codec="copy", allow_cpu_fallback=True)
    assert probe_media_info(output)["audio"]["codec"] == "aac"


def test_card_failing_halfway_is_redone_by_the_processor(monkeypatch, tmp_path):
    video = make_video(tmp_path / "video.mp4", size="320x240", pix_fmt="yuv420p")
    subtitle = tmp_path / "sub.srt"
    subtitle.write_text(SRT, encoding="utf-8")
    output = tmp_path / "out.mp4"
    monkeypatch.setattr(FFmpegWrapper, "can_encode_on_gpu", lambda self, codec="h264": True)
    monkeypatch.setattr(ffmpeg_wrapper._nvenc_manager, "init", lambda **kwargs: None)
    released = []
    monkeypatch.setattr(ffmpeg_wrapper._nvenc_manager, "select_gpu", lambda: 0)
    monkeypatch.setattr(ffmpeg_wrapper._nvenc_manager, "acquire", lambda gpu_id, timeout=600: True)
    monkeypatch.setattr(ffmpeg_wrapper._nvenc_manager, "release", released.append)
    monkeypatch.setattr(FFmpegWrapper, "_resolve_ffmpeg_gpu_id", lambda self, gpu_id: 99)  # 不存在的显卡
    assert FFmpegWrapper().embed_subtitle_hard(video, subtitle, output, allow_cpu_fallback=True)
    assert released == [0]
    assert probe_media_info(output)["video"]["codec"] == "h264"
    output.unlink()
    assert not FFmpegWrapper().embed_subtitle_hard(video, subtitle, output)  # 关闭回退时如实失败
    assert not output.exists()


def test_masking_works_without_card(no_card, tmp_path):
    video = make_video(tmp_path / "video.mp4", size="640x360", pix_fmt="yuv420p")
    output = tmp_path / "masked.mp4"
    assert FFmpegWrapper().mask_violation_segments(
        video, output, [(0, 2)], mask_text="遮罩: 100% 'ok'", allow_cpu_fallback=True)
    assert bright_pixels(output) > 100


def test_filter_text_is_unchanged_for_ordinary_paths():
    assert _filter_value(Path("/data/videos/abc/字幕.ass")) == "'/data/videos/abc/字幕.ass'"
    assert _filter_value("C:/a") == r"'C\:/a'"


@pytest.mark.parametrize("codec, configured, used", [("h264", 23, "23"), ("libx265", 28, "23"), ("hevc", 24, "19")])
def test_processor_quality_follows_the_configured_format(codec, configured, used):
    """给 H.264 定的数值直接用；给 H.265 定的要换算，否则成品会比原片大一倍。"""
    from vat.embedder.ffmpeg_wrapper import FFmpegWrapper
    parameters = FFmpegWrapper._cpu_encoder_params(configured, codec)
    assert parameters[parameters.index("-crf") + 1] == used
