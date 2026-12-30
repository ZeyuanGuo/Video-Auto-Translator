from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from vat.embedder.chunking import plan_chunk_windows
from vat.embedder.ffmpeg_wrapper import FFmpegWrapper


def test_plan_chunk_windows_is_frame_aligned_and_contiguous():
    windows = plan_chunk_windows(300, Fraction(30, 1), [0, 1, 2, 3])

    assert [(item.start_frame, item.end_frame) for item in windows] == [
        (0, 75),
        (75, 150),
        (150, 225),
        (225, 300),
    ]
    assert windows[0].start == 0
    assert windows[-1].end == 10
    assert all(left.end == right.start for left, right in zip(windows, windows[1:]))


def test_plan_uses_frame_count_and_distributes_repeated_gpu_workers():
    windows = plan_chunk_windows(301, Fraction(30000, 1001), [0, 2, 0, 2])
    assert [(window.start_frame, window.end_frame) for window in windows] == [
        (0, 75), (75, 150), (150, 225), (225, 301),
    ]
    assert [window.gpu_id for window in windows] == [0, 2, 0, 2]
    assert windows[-1].end == pytest.approx(301 * 1001 / 30000)


def test_chunk_command_preserves_subtitle_clock_and_caps_actual_frames(tmp_path, monkeypatch):
    from vat.embedder.chunked import _make_video_only_command

    # 只检查命令内容，不要求运行测试的机器有显卡
    monkeypatch.setattr(FFmpegWrapper, "_resolve_ffmpeg_gpu_id", lambda self, gpu_id: gpu_id)

    wrapper = FFmpegWrapper()
    window = plan_chunk_windows(301, Fraction(30000, 1001), [0, 2])[1]
    command = _make_video_only_command(
        wrapper, video_path=tmp_path / "source.mp4", subtitle_path=tmp_path / "full.ass",
        output_path=tmp_path / "chunk.mp4", window=window, video_codec="h264", crf=20,
        preset="p4", gpu_id=2, original_bitrate=1000, fonts_dir=None,
    )
    assert command[command.index("-frames:v") + 1] == "151"
    assert "-t" not in command
    assert "-copyts" in command and "-start_at_zero" not in command
    vf = command[command.index("-vf") + 1]
    assert vf.startswith("ass=")
    assert ",trim=start=5.005000000," in vf
    assert vf.endswith(",setpts=PTS-STARTPTS")


@pytest.mark.parametrize("timestamps,valid", [
    ([0, 3003, 6006, 9009], True),
    ([0, 3153, 6006, 9009], False),
])
def test_cfr_gate_checks_actual_pts_even_when_average_rate_matches(monkeypatch, timestamps, valid):
    from vat.embedder.chunked import _require_constant_frame_rate

    replies = iter([
        {"streams": [{"codec_type": "video", "r_frame_rate": "30000/1001",
                      "avg_frame_rate": "30000/1001", "start_time": "0"}],
         "format": {"start_time": "0"}},
        {"streams": [{"time_base": "1/90000"}], "packets": [{"pts": pts} for pts in timestamps]},
    ])
    monkeypatch.setattr("vat.embedder.chunked.subprocess.run", lambda *a, **kw: SimpleNamespace(stdout=json.dumps(next(replies))))
    if valid:
        _require_constant_frame_rate(Path("source.mp4"))
    else:
        with pytest.raises(RuntimeError, match="实际帧时间间隔不是 CFR"):
            _require_constant_frame_rate(Path("source.mp4"))


def test_frame_count_does_not_treat_packets_as_frames(monkeypatch):
    from vat.embedder.chunked import _probe_video_frame_count

    calls = []
    replies = iter(["N/A\n", "301\n"])
    def fake_probe(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=next(replies))
    monkeypatch.setattr("vat.embedder.chunked.subprocess.run", fake_probe)
    assert _probe_video_frame_count(Path("source.webm")) == 301
    assert "-count_frames" in calls[1]
    assert all("-count_packets" not in command for command in calls)


def test_chunked_rejects_zero_nvenc_slots(tmp_path):
    import vat.embedder.chunked as chunked

    with pytest.raises(ValueError, match="至少为 1"):
        chunked.embed_subtitle_hard_chunked(
            SimpleNamespace(), video_path=tmp_path / "video.mp4",
            subtitle_path=tmp_path / "subtitle.ass", output_path=tmp_path / "out.mp4",
            video_codec="h264", audio_codec="copy", crf=20, preset="p4",
            gpu_devices=[0, 1], max_nvenc_sessions=0,
        )


def test_wrapper_forwards_ass_style_options_to_chunked_path(monkeypatch, tmp_path):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ffmpeg")
    wrapper = FFmpegWrapper()
    captured = {}

    def fake_chunked(_wrapper, **kwargs):
        captured.update(kwargs)
        return True

    monkeypatch.setattr("vat.embedder.chunked.embed_subtitle_hard_chunked", fake_chunked)
    video = tmp_path / "video.mp4"
    subtitle = tmp_path / "translated.ass"
    output = tmp_path / "final.mp4"
    video.write_bytes(b"video")
    subtitle.write_text("ass", encoding="utf-8")

    assert wrapper.embed_subtitle_hard_chunked(
        video,
        subtitle,
        output,
        gpu_devices=[0, 1],
        fonts_dir="/fonts",
        subtitle_style="default",
        style_dir="/styles",
        reference_height=1080,
    ) is True
    assert captured["subtitle_style"] == "default"
    assert captured["style_dir"] == "/styles"
    assert captured["reference_height"] == 1080


def test_chunked_path_preprocesses_ass_once_without_retiming(monkeypatch, tmp_path):
    import vat.embedder.chunked as chunked

    video = tmp_path / "video.mp4"
    subtitle = tmp_path / "translated.ass"
    processed = tmp_path / "processed.ass"
    output = tmp_path / "final.mp4"
    video.write_bytes(b"video")
    subtitle.write_text("original", encoding="utf-8")
    processed.write_text(
        "[Script Info]\n"
        "PlayResX: 1280\nPlayResY: 720\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,WRAPPED\\NLINE\n",
        encoding="utf-8",
    )
    wrapper = SimpleNamespace()
    prepare_calls = []
    encoded_subtitles = []

    monkeypatch.setattr(chunked, "_require_constant_frame_rate", lambda path: None)
    monkeypatch.setattr(chunked, "_subtitle_render_starts", lambda path, windows: [window.start for window in windows])
    monkeypatch.setattr(chunked, "_probe_video_frame_count", lambda path: 2)
    wrapper.get_video_info = lambda path: (
        {"duration": 2.0, "video": {"fps": 1.0}}
        if path == video
        else {"duration": 2.0}
    )
    wrapper._probe_hard_embed_original_bitrate = lambda path: 1000

    def fake_prepare(**kwargs):
        prepare_calls.append(kwargs)
        return processed, []

    wrapper._prepare_hard_embed_ass_subtitle = fake_prepare
    wrapper._cleanup_hard_embed_temp_files = lambda **kwargs: None

    def fake_encode(_wrapper, *, subtitle_path, output_path, **kwargs):
        encoded_subtitles.append(subtitle_path.read_text(encoding="utf-8"))
        output_path.write_bytes(b"chunk")

    monkeypatch.setattr(chunked, "_encode_chunk", fake_encode)
    monkeypatch.setattr(
        chunked,
        "_run_ffmpeg",
        lambda cmd, label: Path(cmd[-1]).write_bytes(b"muxed"),
    )

    assert chunked.embed_subtitle_hard_chunked(
        wrapper,
        video_path=video,
        subtitle_path=subtitle,
        output_path=output,
        video_codec="hevc",
        audio_codec="copy",
        crf=28,
        preset="p4",
        gpu_devices=[0, 1],
        subtitle_style="default",
        style_dir="/styles",
        reference_height=1080,
    ) is True
    assert len(prepare_calls) == 1
    assert prepare_calls[0]["subtitle_style"] == "default"
    assert len(encoded_subtitles) == 2
    assert all("WRAPPED\\NLINE" in text for text in encoded_subtitles)
    assert all("0:00:00.00,0:00:02.00" in text for text in encoded_subtitles)
    assert output.read_bytes() == b"muxed"


def test_chunked_rejects_frame_count_mismatch(monkeypatch, tmp_path):
    import vat.embedder.chunked as chunked

    video = tmp_path / "video.mp4"
    subtitle = tmp_path / "translated.srt"
    output = tmp_path / "final.mp4"
    video.write_bytes(b"video")
    subtitle.write_text("1\n00:00:00,000 --> 00:00:02,000\ntext\n", encoding="utf-8")

    wrapper = SimpleNamespace(
        get_video_info=lambda path: {"duration": 2.0, "video": {"fps": 1.0}},
        _probe_hard_embed_original_bitrate=lambda path: 1000,
    )
    monkeypatch.setattr(chunked, "_require_constant_frame_rate", lambda path: None)
    monkeypatch.setattr(chunked, "_subtitle_render_starts", lambda path, windows: [window.start for window in windows])
    monkeypatch.setattr(
        chunked,
        "_probe_video_frame_count",
        lambda path: 2 if path == video else 0,
    )
    monkeypatch.setattr(
        chunked,
        "_encode_chunk",
        lambda _wrapper, *, output_path, **kwargs: output_path.write_bytes(b"chunk"),
    )
    monkeypatch.setattr(
        chunked,
        "_run_ffmpeg",
        lambda cmd, label: Path(cmd[-1]).write_bytes(b"muxed"),
    )

    with pytest.raises(RuntimeError, match="输出帧数校验失败"):
        chunked.embed_subtitle_hard_chunked(
            wrapper,
            video_path=video,
            subtitle_path=subtitle,
            output_path=output,
            video_codec="hevc",
            audio_codec="copy",
            crf=28,
            preset="p4",
            gpu_devices=[0, 1],
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".final.part*"))


def test_chunked_cleans_part_when_frame_probe_fails(monkeypatch, tmp_path):
    import vat.embedder.chunked as chunked

    video = tmp_path / "video.mp4"
    subtitle = tmp_path / "translated.srt"
    output = tmp_path / "final.mp4"
    video.write_bytes(b"video")
    subtitle.write_text("1\n00:00:00,000 --> 00:00:02,000\ntext\n", encoding="utf-8")

    wrapper = SimpleNamespace(
        get_video_info=lambda path: {"duration": 2.0, "video": {"fps": 1.0}},
        _probe_hard_embed_original_bitrate=lambda path: 1000,
    )
    monkeypatch.setattr(chunked, "_require_constant_frame_rate", lambda path: None)
    monkeypatch.setattr(chunked, "_subtitle_render_starts", lambda path, windows: [window.start for window in windows])

    def fail_on_output(path):
        if path == video:
            return 2
        raise RuntimeError("ffprobe failed")

    monkeypatch.setattr(chunked, "_probe_video_frame_count", fail_on_output)
    monkeypatch.setattr(
        chunked,
        "_encode_chunk",
        lambda _wrapper, *, output_path, **kwargs: output_path.write_bytes(b"chunk"),
    )
    monkeypatch.setattr(
        chunked,
        "_run_ffmpeg",
        lambda cmd, label: Path(cmd[-1]).write_bytes(b"muxed"),
    )

    with pytest.raises(RuntimeError, match="输出帧数无法校验"):
        chunked.embed_subtitle_hard_chunked(
            wrapper,
            video_path=video,
            subtitle_path=subtitle,
            output_path=output,
            video_codec="hevc",
            audio_codec="copy",
            crf=28,
            preset="p4",
            gpu_devices=[0, 1],
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".final.part*"))


@pytest.mark.parametrize("max_sessions, expected_workers", [(1, 3), (4, 8), (5, 8)])
def test_chunk_workers_respect_cap_with_production_session_setting(monkeypatch, tmp_path, max_sessions, expected_workers):
    import vat.embedder.chunked as chunked
    from concurrent.futures import ThreadPoolExecutor

    video = tmp_path / "source.mp4"
    subtitle = tmp_path / "subtitle.srt"
    output = tmp_path / "final.mp4"
    video.write_bytes(b"video")
    subtitle.write_text("subtitle", encoding="utf-8")
    wrapper = SimpleNamespace(get_video_info=lambda path: {"duration": 720, "video": {"fps": 30}})
    monkeypatch.setattr(chunked, "_require_constant_frame_rate", lambda path: None)
    monkeypatch.setattr(chunked, "_probe_video_frame_count", lambda path: 21600)
    monkeypatch.setattr(chunked, "_subtitle_render_starts", lambda path, windows: [window.start for window in windows])
    monkeypatch.setattr(chunked, "_encode_chunk", lambda wrapper, *, output_path, **kw: output_path.write_bytes(b"chunk"))
    monkeypatch.setattr(chunked, "_run_ffmpeg", lambda command, label: Path(command[-1]).write_bytes(b"output"))

    def bounded_executor(*, max_workers, **kwargs):
        assert max_workers == expected_workers
        return ThreadPoolExecutor(max_workers=max_workers, **kwargs)

    monkeypatch.setattr(chunked, "ThreadPoolExecutor", bounded_executor)
    assert chunked.embed_subtitle_hard_chunked(
        wrapper, video_path=video, subtitle_path=subtitle, output_path=output,
        video_codec="h264", audio_codec="copy", crf=28, preset="p4",
        gpu_devices=[0, 2, 3], max_nvenc_sessions=max_sessions,
    )
