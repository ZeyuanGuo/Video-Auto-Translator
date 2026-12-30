"""Completed-live packet continuity, including real fragmented MP4 media."""

from io import StringIO
import json
from pathlib import Path
import shutil
import struct
import subprocess
from types import SimpleNamespace

import pytest

from vat.downloaders.live_integrity import validate_live_media


def _mock_probe(monkeypatch, *, video_pts=(0, 1, 2), audio_pts=(0, 1, 2),
                video_dts=None, time_base="1/25", duration=1, stderr="", exitcode=0):
    streams = [
        {"index": 0, "codec_type": "video", "codec_name": "h264", "time_base": time_base},
        {"index": 1, "codec_type": "audio", "codec_name": "aac", "time_base": time_base,
         "sample_rate": "48000", "channels": 2, "channel_layout": "stereo"},
    ]
    lines = []
    if video_dts is None:
        video_dts = video_pts
    for pts, dts in zip(video_pts, video_dts):
        lines.append(f"stream_index=0|pts={pts}|dts={dts}|duration={duration}\n")
    for pts in audio_pts:
        lines.append(f"stream_index=1|pts={pts}|dts={pts}|duration={duration}\n")

    class ProbeProcess:
        stdout = StringIO("".join(lines))

        def poll(self):
            return exitcode

        def wait(self):
            return exitcode

    def popen(_command, **kwargs):
        kwargs["stderr"].write(stderr)
        return ProbeProcess()

    monkeypatch.setattr("vat.downloaders.live_integrity.subprocess.run",
                        lambda *args, **kwargs: SimpleNamespace(stdout=json.dumps({"streams": streams})))
    monkeypatch.setattr("vat.downloaders.live_integrity.subprocess.Popen", popen)


def test_valid_b_frame_presentation_order_and_audio_layout(monkeypatch):
    _mock_probe(monkeypatch, video_pts=(0, 2, 1), video_dts=(-1, 0, 1))
    result = validate_live_media(Path("live.mp4"))
    assert result["streams"][0]["packet_count"] == 3
    assert result["streams"][0]["covered_duration"] == pytest.approx(0.12)
    assert result["streams"][1]["sample_rate"] == 48000
    assert result["streams"][1]["channels"] == 2
    assert result["streams"][1]["channel_layout"] == "stereo"


@pytest.mark.parametrize("pts,match", [
    ((0, 1, 4), "缺片/时间空洞"),
    ((0, 1, 3), "缺片/时间空洞"),
    ((0, 0, 1), "DTS 重复或倒退"),
    ((0, 2, 1), "DTS 重复或倒退"),
])
def test_rejects_holes_and_decoder_order_errors(monkeypatch, pts, match):
    _mock_probe(monkeypatch, video_pts=pts)
    with pytest.raises(RuntimeError, match=match):
        validate_live_media(Path("live.mp4"))


def test_rejects_duplicate_presentation_timestamp_with_valid_dts(monkeypatch):
    _mock_probe(monkeypatch, video_pts=(0, 0, 1), video_dts=(-1, 0, 1))
    with pytest.raises(RuntimeError, match="PTS 重复"):
        validate_live_media(Path("live.mp4"))


def test_rejects_packet_overlap(monkeypatch):
    _mock_probe(monkeypatch, duration=3)
    with pytest.raises(RuntimeError, match="packet 重叠"):
        validate_live_media(Path("live.mp4"))


def test_allows_one_tick_rounding_not_a_missing_frame(monkeypatch):
    _mock_probe(monkeypatch, video_pts=(0, 34, 67), video_dts=(0, 34, 67),
                audio_pts=(0, 33, 66), time_base="1/1000", duration=33)
    assert validate_live_media(Path("live.webm"))["duration"] == pytest.approx(0.1)


@pytest.mark.parametrize("video_pts,audio_pts,match", [
    ((5, 6, 7), (5, 6, 7), "不是从开头开始"),
    ((0, 1, 2, 3, 4, 5), (0, 1, 2), "结束偏移"),
    ((0, 1, 2), (), "轨道没有 packet"),
])
def test_rejects_truncated_start_or_audio_video_tail(monkeypatch, video_pts, audio_pts, match):
    _mock_probe(monkeypatch, video_pts=video_pts, audio_pts=audio_pts)
    with pytest.raises(RuntimeError, match=match):
        validate_live_media(Path("live.mp4"))


@pytest.mark.parametrize("error,code", [("broken input", 0), ("", 1)])
def test_rejects_demux_errors_even_with_normal_duration(monkeypatch, error, code):
    _mock_probe(monkeypatch, stderr=error, exitcode=code)
    with pytest.raises(RuntimeError, match="packet 探测失败"):
        validate_live_media(Path("live.mp4"))


def _run(command):
    return subprocess.run(command, capture_output=True, text=True, check=True)


@pytest.fixture(scope="module")
def fragmented_source(tmp_path_factory):
    if (not shutil.which("ffmpeg") or not shutil.which("ffprobe")
            or not shutil.which("nvidia-smi")):
        pytest.skip("FFmpeg is required")
    try:
        gpu = _run(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits"])
    except subprocess.CalledProcessError:
        pytest.skip("nvidia-smi 无法查询当前 GPU")
    available = [int(parts[0]) for line in gpu.stdout.splitlines()
                 if len(parts := [part.strip() for part in line.split(",")]) == 3
                 and int(parts[1]) > 8192 and int(parts[2]) < 20]
    if not available:
        pytest.skip("No idle GPU for explicit NVENC media fixture; no CPU fallback")
    root = tmp_path_factory.mktemp("live-integrity-media")
    source = root / "complete.mp4"
    try:
        _run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=997:sample_rate=48000",
            "-t", "12", "-c:v", "h264_nvenc", "-gpu", str(available[-1]),
            "-preset", "p4", "-g", "30", "-bf", "3", "-c:a", "aac", "-ac", "2",
            "-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(source),
        ])
    except subprocess.CalledProcessError as exc:
        if any(reason in (exc.stderr or "").lower() for reason in ("no capable devices", "libnvidia-encode")):
            pytest.skip("nvidia-smi 有空闲卡，但 FFmpeg 当前无法建立 NVENC 会话")
        raise
    return root, source


def _boxes(data):
    offset = 0
    while offset < len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        if size == 1:
            size = struct.unpack_from(">Q", data, offset + 8)[0]
        assert size > 0
        yield kind, data[offset:offset + size]
        offset += size
    assert offset == len(data)


def test_real_fragmented_mp4_b_frames_are_accepted(fragmented_source):
    _, source = fragmented_source
    info = json.loads(_run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(source)]).stdout)
    assert info["streams"][0]["has_b_frames"] > 0
    report = validate_live_media(source)
    assert report["streams"][0]["packet_count"] == 360
    assert report["streams"][1]["channels"] == 2


def test_real_dropped_fragment_is_rejected_despite_normal_container_duration(fragmented_source):
    root, source = fragmented_source
    boxes = list(_boxes(source.read_bytes()))
    moofs = [index for index, (kind, _) in enumerate(boxes) if kind == b"moof"]
    assert len(moofs) >= 4
    drop = moofs[len(moofs) // 2]
    assert boxes[drop + 1][0] == b"mdat"
    broken = root / "missing-middle.mp4"
    broken.write_bytes(b"".join(data for index, (_, data) in enumerate(boxes)
                                if index not in {drop, drop + 1}))
    duration = json.loads(_run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                               "-of", "json", str(broken)]).stdout)["format"]["duration"]
    assert float(duration) > 11
    with pytest.raises(RuntimeError, match="缺片/时间空洞"):
        validate_live_media(broken)


@pytest.mark.parametrize("audio_shift,common_shift,match", [
    (0.3, 0, "起点"), (0, 3, "不是从开头开始"),
])
def test_real_timestamp_shift_is_rejected(fragmented_source, audio_shift, common_shift, match):
    root, source = fragmented_source
    shifted = root / f"shift-{audio_shift}-{common_shift}.mp4"
    _run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
        "-itsoffset", str(audio_shift), "-i", str(source), "-map", "0:v", "-map", "1:a",
        "-c", "copy", "-output_ts_offset", str(common_shift), str(shifted),
    ])
    with pytest.raises(RuntimeError, match=match):
        validate_live_media(shifted)
