"""Packet coverage gate for completed live and replay downloads."""

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile


def validate_live_media(path: Path) -> dict:
    """Reject missing/duplicated media intervals before publishing a download.

    Stream metadata is small JSON; packets are consumed as compact lines, not
    a multi-million-packet JSON document. Presentation intervals are sorted to
    support B frames, while DTS ordering is checked in demux order. This proves
    continuous local timestamps, not content equality to a re-encoded replay.
    """
    path = Path(path)
    try:
        metadata = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
            capture_output=True, text=True, check=True,
        )
        streams = {
            stream["index"]: stream
            for stream in json.loads(metadata.stdout).get("streams", [])
            if stream.get("codec_type") in {"video", "audio"}
        }
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as exc:
        raise RuntimeError(f"直播媒体完整性检查无法读取流信息: {path}") from exc
    if not any(stream["codec_type"] == "video" for stream in streams.values()):
        raise RuntimeError(f"直播媒体完整性检查缺少视频轨: {path}")
    if not any(stream["codec_type"] == "audio" for stream in streams.values()):
        raise RuntimeError(f"直播媒体完整性检查缺少音频轨: {path}")

    intervals = {index: [] for index in streams}
    previous_dts = {}
    command = [
        "ffprobe", "-v", "error", "-show_packets",
        "-show_entries", "packet=stream_index,pts,dts,duration", "-of", "compact=p=0:nk=0",
        str(path),
    ]
    # Keep stderr off the pipe: malformed media can emit enough errors to block
    # ffprobe while the caller is consuming stdout.
    with tempfile.TemporaryFile(mode="w+t") as errors:
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, text=True)
        except OSError as exc:
            raise RuntimeError(f"直播媒体完整性检查无法启动 ffprobe: {path}") from exc
        try:
            for line in process.stdout:
                fields = dict(
                    field.split("=", 1) for field in line.strip().split("|") if "=" in field
                )
                if "stream_index" not in fields:
                    continue
                index = int(fields["stream_index"])
                if index not in intervals:
                    continue
                try:
                    pts = int(fields["pts"])
                    duration = int(fields["duration"])
                except (KeyError, ValueError) as exc:
                    raise RuntimeError(
                        f"直播媒体完整性检查缺少 packet PTS/duration: stream={index}, {path}"
                    ) from exc
                if duration <= 0:
                    raise RuntimeError(f"直播媒体 packet 时长无效: stream={index}, {path}")
                dts = fields.get("dts", "N/A")
                if dts != "N/A":
                    dts = int(dts)
                    if index in previous_dts and dts <= previous_dts[index]:
                        raise RuntimeError(f"直播媒体 DTS 重复或倒退: stream={index}, {path}")
                    previous_dts[index] = dts
                intervals[index].append((pts, duration))
            returncode = process.wait()
            errors.seek(0)
            probe_errors = errors.read(1000).strip()
            if returncode or probe_errors:
                raise RuntimeError(
                    f"直播媒体 packet 探测失败: code={returncode}, {probe_errors}, {path}"
                )
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
                process.wait()

    report = []
    for index, stream in streams.items():
        packets = intervals[index]
        if not packets:
            raise RuntimeError(f"直播媒体轨道没有 packet: stream={index}, {path}")
        time_base = Fraction(stream["time_base"])
        rounding_ticks = 1 if time_base <= Fraction(1, 1000) else 0
        packets.sort()
        first_pts = packets[0][0]
        previous_end = first_pts
        previous_pts = None
        covered_ticks = 0
        for pts, duration in packets:
            if pts == previous_pts:
                raise RuntimeError(f"直播媒体 PTS 重复: stream={index}, {path}")
            delta = pts - previous_end
            # Millisecond containers round adjacent frame boundaries by a tick.
            # An omitted audio/video packet is larger than that rounding unit.
            if abs(delta) > rounding_ticks:
                kind = "缺片/时间空洞" if delta > 0 else "packet 重叠"
                raise RuntimeError(
                    f"直播媒体{kind}: {stream['codec_type']} stream={index}, "
                    f"{float(previous_end * time_base):.6f}s -> {float(pts * time_base):.6f}s "
                    f"(delta={float(delta * time_base):.6f}s), {path}"
                )
            previous_end = pts + duration
            previous_pts = pts
            covered_ticks += duration
        item = {
            "index": index,
            "type": stream["codec_type"],
            "codec": stream.get("codec_name", ""),
            "time_base": str(time_base),
            "start": float(first_pts * time_base),
            "end": float(previous_end * time_base),
            "packet_count": len(packets),
            "covered_duration": float(covered_ticks * time_base),
        }
        if stream["codec_type"] == "audio":
            item.update({
                "sample_rate": int(stream.get("sample_rate", 0)),
                "channels": stream.get("channels", 0),
                "channel_layout": stream.get("channel_layout", ""),
            })
        report.append(item)

    # A normal video frame and AAC/Opus priming/tail fit within 100 ms. Larger
    # initial offsets or asymmetric endings mean the download is not complete.
    starts = [stream["start"] for stream in report]
    ends = [stream["end"] for stream in report]
    av_tolerance = 0.1 + 1e-6
    if max(starts) - min(starts) > av_tolerance:
        raise RuntimeError(f"直播媒体音视频起点偏移: starts={starts}, {path}")
    if any(abs(start) > av_tolerance for start in starts):
        raise RuntimeError(f"直播媒体不是从开头开始: starts={starts}, {path}")
    if max(ends) - min(ends) > av_tolerance:
        raise RuntimeError(f"直播媒体音视频结束偏移: ends={ends}, {path}")
    return {"streams": report, "duration": max(ends) - min(starts)}
