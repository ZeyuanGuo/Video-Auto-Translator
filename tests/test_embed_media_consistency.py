"""Raw libass rendering invariants, independent of lossy encoder differences."""

from fractions import Fraction
from pathlib import Path
import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from vat.embedder.chunked import (
    _make_video_only_command,
    _require_constant_frame_rate,
    _subtitle_render_starts,
)
from vat.embedder.chunking import plan_chunk_windows
from vat.embedder.ffmpeg_wrapper import FFmpegWrapper


pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg/libass is required for raw subtitle rendering checks",
)

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 320
PlayResY: 180

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

EVENTS = {
    "short": "Dialogue: 0,0:00:05.00,0:00:05.01,Default,,0,0,0,,SHORT",
    "static": "Dialogue: 0,0:00:04.00,0:00:05.04,Default,,0,0,0,,STATIC",
    "move": r"Dialogue: 0,0:00:00.00,0:00:10.00,Default,,0,0,0,,{\move(30,90,290,90)}MOVE",
    "effects": r"Dialogue: 0,0:00:00.00,0:00:10.00,Default,,0,0,0,,{\fad(500,500)\t(0,10000,\fs36)\k400}ONE{\k600}TWO",
    "collision": """Dialogue: 0,0:00:00.00,0:00:04.90,Default,,0,0,0,,EARLY
Dialogue: 0,0:00:01.00,0:00:10.00,Default,,0,0,0,,SURVIVE
Dialogue: 1,0:00:04.90,0:00:07.00,Default,,0,0,0,,LAYER""",
}


def _run(command):
    subprocess.run(command, capture_output=True, text=True, check=True)


def _raw_command(**kwargs):
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(kwargs["video_path"]),
        "-map", "0:v:0", "-vf", kwargs["vf"], "-c:v", "rawvideo", "-threads", "1", "-c:a", "copy",
        "-movflags", "+faststart", "-f", "framemd5", str(kwargs["output_path"]),
    ]


def _frame_hashes(path):
    return [
        line.rsplit(",", 1)[1].strip()
        for line in path.read_text().splitlines()
        if not line.startswith("#")
    ]


def _assert_render_matches_single_pass(root, source, subtitle, fps, frame_count, chunk_count):
    wrapper = FFmpegWrapper()
    raw_wrapper = SimpleNamespace(
        _build_hard_embed_subtitle_filter=wrapper._build_hard_embed_subtitle_filter,
        _build_hard_embed_ffmpeg_command=_raw_command,
    )
    baseline = root / "boundary-baseline.md5"
    _run(_raw_command(
        video_path=source, output_path=baseline,
        vf=wrapper._build_hard_embed_subtitle_filter(
            subtitle_ext=subtitle.suffix, processed_subtitle=subtitle, fonts_dir=None,
        ),
    ))
    windows = plan_chunk_windows(frame_count, fps, [0] * chunk_count)
    render_starts = _subtitle_render_starts(subtitle, windows)
    chunk_hashes = []
    for window in windows:
        output = root / f"boundary-chunk-{window.index}.md5"
        _run(_make_video_only_command(
            raw_wrapper, video_path=source, subtitle_path=subtitle, output_path=output,
            window=window, video_codec="h264", crf=12, preset="p4", gpu_id=0,
            original_bitrate=1000, fonts_dir=None, render_start=render_starts[window.index],
        ))
        chunk_hashes.extend(_frame_hashes(output))
    expected_hashes = _frame_hashes(baseline)
    assert len(expected_hashes) == frame_count
    assert len(chunk_hashes) == frame_count, f"expected={frame_count}, actual={len(chunk_hashes)}"
    mismatches = [index for index, (left, right) in enumerate(zip(expected_hashes, chunk_hashes))
                  if left != right]
    assert not mismatches, f"mismatch_count={len(mismatches)}, first_frames={mismatches[:20]}"


def _compressed_source(root, fps, frame_count, *, start_offset=0, audio_offset=None):
    source = root / "source.mp4"
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if audio_offset is not None and audio_offset < 0:
        command.extend(["-itsoffset", str(-audio_offset)])
    command.extend(["-f", "lavfi", "-i", f"testsrc2=s=320x180:r={fps}"])
    if audio_offset is not None:
        command.extend([
            "-itsoffset", str(max(0, audio_offset)), "-f", "lavfi", "-i",
            "sine=frequency=997:sample_rate=48000", "-c:a", "aac", "-shortest",
        ])
    command.extend([
        "-frames:v", str(frame_count), "-c:v", "libx264", "-threads", "1",
        "-pix_fmt", "yuv420p", "-g", "48", "-bf", "3", "-vsync", "0",
        "-output_ts_offset", str(start_offset), str(source),
    ])
    _run(command)
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(source),
    ], capture_output=True, text=True, check=True)
    return source, json.loads(probe.stdout)


@pytest.fixture(scope="module", params=["30000/1001", "60000/1001", "30"])
def raw_source(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("embed-render")
    fps = Fraction(request.param)
    frame_count = 301 if fps < 40 else 601
    source = root / "source.nut"
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
        f"testsrc2=s=320x180:r={request.param}", "-frames:v", str(frame_count),
        "-c:v", "rawvideo", "-threads", "1", "-f", "nut", str(source),
    ])
    return root, source, fps, frame_count


@pytest.mark.parametrize("event", EVENTS.values(), ids=EVENTS.keys())
def test_chunk_raw_render_matches_every_single_pass_frame(raw_source, event):
    root, source, fps, frame_count = raw_source
    subtitle = root / "subtitle.ass"
    subtitle.write_text(ASS_HEADER + event + "\n", encoding="utf-8")
    wrapper = FFmpegWrapper()
    raw_wrapper = SimpleNamespace(
        _build_hard_embed_subtitle_filter=wrapper._build_hard_embed_subtitle_filter,
        _build_hard_embed_ffmpeg_command=_raw_command,
    )
    baseline = root / "baseline.md5"
    _run(_raw_command(
        video_path=source, output_path=baseline,
        vf=wrapper._build_hard_embed_subtitle_filter(
            subtitle_ext=".ass", processed_subtitle=subtitle, fonts_dir=None,
        ),
    ))
    windows = plan_chunk_windows(frame_count, fps, [0, 2])
    render_starts = _subtitle_render_starts(subtitle, windows)
    chunk_hashes = []
    for window in windows:
        output = root / f"chunk-{window.index}.md5"
        _run(_make_video_only_command(
            raw_wrapper, video_path=source, subtitle_path=subtitle, output_path=output,
            window=window, video_codec="h264", crf=12, preset="p4", gpu_id=window.gpu_id,
            original_bitrate=1000, fonts_dir=None, render_start=render_starts[window.index],
        ))
        chunk_hashes.extend(_frame_hashes(output))
    assert len(chunk_hashes) == frame_count
    assert chunk_hashes == _frame_hashes(baseline)


def test_chunk_srt_render_matches_every_single_pass_frame(raw_source):
    root, source, fps, frame_count = raw_source
    subtitle = root / "subtitle.srt"
    subtitle.write_text(
        "1\n00:00:05,000 --> 00:00:05,010\nSHORT\n\n"
        "2\n00:00:04,000 --> 00:00:05,040\nSTATIC\n\n",
        encoding="utf-8",
    )
    wrapper = FFmpegWrapper()
    raw_wrapper = SimpleNamespace(
        _build_hard_embed_subtitle_filter=wrapper._build_hard_embed_subtitle_filter,
        _build_hard_embed_ffmpeg_command=_raw_command,
    )
    baseline = root / "srt-baseline.md5"
    _run(_raw_command(
        video_path=source, output_path=baseline,
        vf=wrapper._build_hard_embed_subtitle_filter(
            subtitle_ext=".srt", processed_subtitle=subtitle, fonts_dir=None,
        ),
    ))
    windows = plan_chunk_windows(frame_count, fps, [0, 2])
    render_starts = _subtitle_render_starts(subtitle, windows)
    chunk_hashes = []
    for window in windows:
        output = root / f"srt-chunk-{window.index}.md5"
        _run(_make_video_only_command(
            raw_wrapper, video_path=source, subtitle_path=subtitle, output_path=output,
            window=window, video_codec="h264", crf=12, preset="p4", gpu_id=window.gpu_id,
            original_bitrate=1000, fonts_dir=None, render_start=render_starts[window.index],
        ))
        chunk_hashes.extend(_frame_hashes(output))
    assert len(chunk_hashes) == frame_count
    assert chunk_hashes == _frame_hashes(baseline)


@pytest.mark.parametrize("fps,frame_count,chunk_count,boundary", [
    ("24000/1001", 241, 3, "0:00:03.33"),
    ("25", 251, 4, "0:00:02.48"),
    ("30", 241, 8, "0:00:01.00"),
])
def test_b_frame_input_and_multiple_chunks_preserve_boundary_events(
    tmp_path, fps, frame_count, chunk_count, boundary,
):
    source, probe = _compressed_source(tmp_path, fps, frame_count)
    video = next(stream for stream in probe["streams"] if stream["codec_type"] == "video")
    assert video["has_b_frames"] > 0
    _require_constant_frame_rate(source)
    centiseconds = int(boundary[-2:])
    short_end = boundary[:-2] + f"{centiseconds + 1:02d}"
    subtitle = tmp_path / "boundary.ass"
    subtitle.write_text(ASS_HEADER + "\n".join([
        f"Dialogue: 0,0:00:00.00,{boundary},Default,,0,0,0,,END",
        f"Dialogue: 0,{boundary},{short_end},Default,,0,0,0,,SHORT",
        f"Dialogue: 0,{short_end},0:00:10.00,Default,,0,0,0,,NEXT",
        r"Dialogue: 1,0:00:00.00,0:00:10.00,Default,,0,0,0,,{\move(30,65,290,65)\t(0,10000,\fs30)}MOVE",
    ]) + "\n", encoding="utf-8")
    _assert_render_matches_single_pass(
        tmp_path, source, subtitle, Fraction(fps), frame_count, chunk_count,
    )


@pytest.mark.parametrize("fps,frame_count,chunk_count", [
    ("24000/1001", 241, 3),
    ("25", 251, 4),
])
def test_subframe_gaps_between_collision_groups_preserve_every_frame(
    tmp_path, fps, frame_count, chunk_count,
):
    source, _ = _compressed_source(tmp_path, fps, frame_count)
    _require_constant_frame_rate(source)
    subtitle = tmp_path / "collision-gap.ass"
    subtitle.write_text(ASS_HEADER + "\n".join([
        "Dialogue: 0,0:00:00.00,0:00:02.43,Default,,0,0,0,,FIRST EARLY",
        "Dialogue: 0,0:00:01.00,0:00:02.45,Default,,0,0,0,,FIRST SURVIVE",
        "Dialogue: 0,0:00:02.46,0:00:03.29,Default,,0,0,0,,SECOND EARLY",
        "Dialogue: 0,0:00:02.47,0:00:03.30,Default,,0,0,0,,SECOND SURVIVE",
        "Dialogue: 0,0:00:03.30,0:00:04.00,Default,,0,0,0,,ADJACENT",
        "Dialogue: 0,0:00:03.31,0:00:10.00,Default,,0,0,0,,THIRD SURVIVE",
    ]) + "\n", encoding="utf-8")
    _assert_render_matches_single_pass(
        tmp_path, source, subtitle, Fraction(fps), frame_count, chunk_count,
    )


def test_nonzero_container_start_is_rejected_before_chunking(tmp_path):
    source, probe = _compressed_source(tmp_path, "25", 251, start_offset=3)
    video = next(stream for stream in probe["streams"] if stream["codec_type"] == "video")
    assert float(video["start_time"]) == pytest.approx(3)
    assert float(probe["format"]["start_time"]) == pytest.approx(3)
    with pytest.raises(RuntimeError, match="时间轴起点非零"):
        _require_constant_frame_rate(source)


def test_audio_start_after_video_does_not_shift_subtitle_rendering(tmp_path):
    source, probe = _compressed_source(tmp_path, "25", 251, audio_offset=0.12)
    video = next(stream for stream in probe["streams"] if stream["codec_type"] == "video")
    audio = next(stream for stream in probe["streams"] if stream["codec_type"] == "audio")
    assert float(audio["start_time"]) - float(video["start_time"]) > 0.09
    _require_constant_frame_rate(source)
    subtitle = tmp_path / "audio-offset.ass"
    subtitle.write_text(ASS_HEADER + EVENTS["collision"] + "\n", encoding="utf-8")
    _assert_render_matches_single_pass(tmp_path, source, subtitle, Fraction(25), 251, 4)


def test_video_start_after_audio_is_rejected_before_chunking(tmp_path):
    source, probe = _compressed_source(tmp_path, "25", 251, audio_offset=-0.12)
    video = next(stream for stream in probe["streams"] if stream["codec_type"] == "video")
    audio = next(stream for stream in probe["streams"] if stream["codec_type"] == "audio")
    assert float(audio["start_time"]) < float(video["start_time"])
    with pytest.raises(RuntimeError, match="源视频轨相对容器延迟开始"):
        _require_constant_frame_rate(source)


def test_chunk_concat_preserves_delayed_audio_timeline_and_samples(monkeypatch, tmp_path):
    import vat.embedder.chunked as chunked

    source, probe = _compressed_source(tmp_path, "25", 251, audio_offset=0.12)
    video = next(stream for stream in probe["streams"] if stream["codec_type"] == "video")
    audio = next(stream for stream in probe["streams"] if stream["codec_type"] == "audio")
    assert float(audio["start_time"]) - float(video["start_time"]) > 0.09
    subtitle = tmp_path / "mux.ass"
    subtitle.write_text(ASS_HEADER + EVENTS["collision"] + "\n", encoding="utf-8")
    wrapper = FFmpegWrapper()

    def lossless_command(**kwargs):
        return [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(kwargs["video_path"]),
            "-vf", kwargs["vf"], "-c:v", "ffv1", "-threads", "1", "-c:a", "copy",
            "-movflags", "+faststart", str(kwargs["output_path"]),
        ]

    # Substitute only encoding and allocation; exercise the production split,
    # full subtitle clock, concat and original-audio remux without using GPUs.
    monkeypatch.setattr(wrapper, "_build_hard_embed_ffmpeg_command", lossless_command)

    def encode_losslessly(current_wrapper, **kwargs):
        _run(_make_video_only_command(
            current_wrapper, gpu_id=kwargs["window"].gpu_id,
            **{key: value for key, value in kwargs.items() if key != "max_nvenc_sessions"},
        ))

    monkeypatch.setattr(chunked, "_encode_chunk", encode_losslessly)
    baseline = tmp_path / "single.mkv"
    vf = wrapper._build_hard_embed_subtitle_filter(
        subtitle_ext=".ass", processed_subtitle=subtitle, fonts_dir=None,
    )
    _run(lossless_command(video_path=source, output_path=baseline, vf=vf))
    output = tmp_path / "chunked.mkv"
    assert chunked.embed_subtitle_hard_chunked(
        wrapper, video_path=source, subtitle_path=subtitle, output_path=output,
        video_codec="h264", audio_codec="copy", crf=12, preset="p4",
        gpu_devices=[0, 1, 2, 3],
    )
    hashes = []
    audio_timelines = []
    audio_sample_hashes = []
    for path in (baseline, output):
        frame_hashes = path.with_suffix(".md5")
        _run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
            "-map", "0:v:0", "-c:v", "rawvideo", "-threads", "1", "-f", "framemd5", str(frame_hashes),
        ])
        hashes.append(_frame_hashes(frame_hashes))
        timeline = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_packets",
            "-show_entries", "packet=pts_time,duration_time", "-of", "json", str(path),
        ], capture_output=True, text=True, check=True)
        audio_timelines.append(json.loads(timeline.stdout)["packets"])
        samples = subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-map", "0:a:0",
            "-c:a", "pcm_s16le", "-f", "hash", "-hash", "sha256", "-",
        ], capture_output=True, text=True, check=True)
        audio_sample_hashes.append(samples.stdout)
    assert len(hashes[0]) == len(hashes[1]) == 251
    assert hashes[0] == hashes[1]
    assert audio_timelines[0] == audio_timelines[1]
    assert audio_sample_hashes[0] == audio_sample_hashes[1]
