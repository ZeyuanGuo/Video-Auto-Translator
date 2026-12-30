"""媒体音频基础操作。"""

import json
import os
import subprocess
from pathlib import Path
from typing import Optional

from ..utils.logger import setup_logger

logger = setup_logger("media.audio")

_SAMPLE_BYTES = {"pcm_s16le": 2, "pcm_s24le": 3, "pcm_s32le": 4, "pcm_f32le": 4}


def extract_audio_ffmpeg(
    video_path: Path,
    audio_path: Path,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    codec: str = "pcm_s16le",
    reuse: bool = False,
) -> None:
    """
    使用 ffmpeg 从视频中提取音频。

    先写到旁边的临时文件，ffmpeg 正常结束后才改成正式名字，所以中途停止、断电或磁盘写满都不会
    留下半截音频。reuse 为真时，已有的音频和视频里的音轨一样长就直接使用。

    成功时不返回值，失败时抛异常。
    """
    if not video_path.exists():
        raise FileNotFoundError(f"输入视频文件不存在: {video_path}")

    bytes_per_second = sample_rate * channels * _SAMPLE_BYTES.get(codec, 0)
    expected = _audio_track_seconds(video_path) if bytes_per_second else None
    if reuse and expected and audio_path.exists() and not _too_short(audio_path, bytes_per_second, expected):
        return

    audio_path.parent.mkdir(parents=True, exist_ok=True)
    partial = audio_path.with_name(f"{audio_path.stem}.{os.getpid()}.part{audio_path.suffix}")

    cmd = [
        'ffmpeg',
        '-i', str(video_path),
        '-vn',
        '-af', 'aresample=async=1',
        '-acodec', codec,
        '-ac', str(channels),
        '-ar', str(sample_rate),
        '-y',
        str(partial)
    ]

    try:
        try:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"音频提取失败: {e.stderr}") from e

        if not partial.exists():
            raise RuntimeError(f"音频提取完成但未生成文件: {audio_path}")
        if expected and _too_short(partial, bytes_per_second, expected):
            # 有的视频自己标错了时长，所以只提醒，不当作失败
            logger.warning("%s 的音轨标称 %.0f 秒，提取到 %.0f 秒，视频文件可能不完整",
                           video_path.name, expected, _seconds(partial, bytes_per_second))
        os.replace(partial, audio_path)
    finally:
        partial.unlink(missing_ok=True)


def _seconds(audio_path: Path, bytes_per_second: int) -> float:
    """按文件大小算出 PCM 音频的长度。超过 4 GB 时 WAV 文件头里记的长度不可靠。"""
    return audio_path.stat().st_size / bytes_per_second


def _too_short(audio_path: Path, bytes_per_second: int, expected: float) -> bool:
    return _seconds(audio_path, bytes_per_second) < expected - max(5.0, expected * 0.01)


def _audio_track_seconds(video_path: Path) -> Optional[float]:
    """音轨的长度；文件里没有单独记录音轨长度时返回 None。"""
    command = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
               "stream=duration:stream_tags=DURATION", "-of", "json", str(video_path)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        stream = (json.loads(result.stdout).get("streams") or [{}])[0]
        if stream.get("duration") not in (None, "N/A"):
            return float(stream["duration"])
        tag = next((value for name, value in (stream.get("tags") or {}).items() if name.upper() == "DURATION"), None)
        if tag:  # mkv 和 webm 写成 01:02:03.456
            hours, minutes, seconds = tag.split(":")
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired) as exc:
        logger.warning("查不到音轨长度: %s", exc)
    return None
