"""实验性的单视频分块硬字幕编码实现。

该路径用于边界和性能实验，不承诺最终编码像素与连续单片编码严格一致；
生产流程固定调用连续编码器，只有通过逐帧零差异门禁后才可重新启用分块。
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import tempfile
import json
import time
from fractions import Fraction
from typing import Callable, Optional, Sequence

from .chunking import ChunkWindow, plan_chunk_windows
from vat.utils.logger import setup_logger

logger = setup_logger("embedder.chunked")


def _quote_concat_path(path: Path) -> str:
    return str(path).replace("'", "'\\''")


def _probe_video_frame_count(path: Path) -> int:
    """Use container frame metadata, otherwise count decoded video frames.

    Packets are not frames for every codec/container. NVENC MP4 outputs have
    frame metadata; formats without it need the slower decode check.
    """
    metadata = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=nb_frames", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if metadata.isdigit() and int(metadata) > 0:
        return int(metadata)
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    value = result.stdout.strip()
    if not value.isdigit():
        raise RuntimeError(f"无法读取视频帧数: {path}")
    return int(value)


def _require_constant_frame_rate(path: Path) -> None:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,r_frame_rate,avg_frame_rate,start_time:format=start_time",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    probe = json.loads(result.stdout)
    streams = probe.get("streams", [])
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if not video_streams:
        raise RuntimeError("无法读取视频帧率")
    if len(video_streams) != 1 or len(audio_streams) > 1:
        raise RuntimeError("分块嵌字只支持单视频轨和至多一个音轨，使用单片以保持选轨一致")
    stream = video_streams[0]
    def rate(value: str) -> float:
        numerator, denominator = value.split("/", 1)
        denominator_value = float(denominator)
        return float(numerator) / denominator_value if denominator_value else 0.0
    if abs(rate(stream.get("r_frame_rate", "0/1")) - rate(stream.get("avg_frame_rate", "0/1"))) > 0.01:
        raise RuntimeError("分块嵌字只支持 CFR 视频，检测到 VFR")
    stream_start = float(stream.get("start_time") or 0)
    format_start = float(probe.get("format", {}).get("start_time") or 0)
    if abs(stream_start - format_start) > 1e-6:
        raise RuntimeError("源视频轨相对容器延迟开始，使用单片以保持音画时间轴")
    if abs(stream_start) > 1e-6 or abs(format_start) > 1e-6:
        raise RuntimeError("源视频时间轴起点非零，使用单片以保持字幕时间轴")
    # Equal average/nominal rates do not prove CFR: alternating long/short
    # frame intervals can have exactly the same average. Check presentation
    # timestamps, not decode order (B-frame packets are reordered).
    timeline = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
         "-show_entries", "packet=pts:stream=time_base", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    timeline_info = json.loads(timeline.stdout)
    time_base = Fraction(timeline_info["streams"][0]["time_base"])
    ticks_per_frame = float(1 / Fraction(stream["r_frame_rate"]) / time_base)
    timestamps = sorted(int(packet["pts"]) for packet in timeline_info["packets"])
    if not timestamps or any(
        abs((timestamp - timestamps[0]) - index * ticks_per_frame) > 1
        for index, timestamp in enumerate(timestamps)
    ):
        raise RuntimeError("源视频实际帧时间间隔不是 CFR，使用单片以保持画面时间轴")


def _run_ffmpeg(cmd: list[str], *, label: str) -> None:
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        if cmd and isinstance(cmd[-1], str):
            Path(cmd[-1]).unlink(missing_ok=True)
        detail = (exc.stderr or "").strip().splitlines()[-5:]
        raise RuntimeError(f"分块 {label} FFmpeg 失败: {'; '.join(detail)}") from exc


def _subtitle_render_starts(subtitle_path: Path, windows: Sequence[ChunkWindow]) -> list[float]:
    """Start at the active overlap group's beginning to reproduce ASS layout.

    Libass retains a line's collision placement after another line expires.
    Rendering only the first chunk frame is insufficient, even with the full
    subtitle file. A subtitle-free point resets that history. FFprobe parses
    ASS/SRT packets so this does not duplicate either subtitle format parser.
    """
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "s:0", "-show_packets",
         "-show_entries", "packet=pts_time,duration_time", "-of", "json", str(subtitle_path)],
        capture_output=True, text=True, check=True,
    )
    packets = json.loads(result.stdout).get("packets", [])
    intervals = sorted(
        (float(packet["pts_time"]), float(packet["pts_time"]) + float(packet["duration_time"]))
        for packet in packets
    )
    groups: list[tuple[float, float]] = []
    for start, end in intervals:
        if groups and start < groups[-1][1]:
            groups[-1] = (groups[-1][0], max(end, groups[-1][1]))
        else:
            groups.append((start, end))
    render_starts = []
    for window in windows:
        render_start = window.start
        for start, end in groups:
            if start <= window.start < end:
                render_start = max(0.0, start)
                break
        render_starts.append(render_start)
    return render_starts


def _make_video_only_command(
    wrapper,
    *,
    video_path: Path,
    subtitle_path: Path,
    output_path: Path,
    window: ChunkWindow,
    video_codec: str,
    crf: int,
    preset: str,
    gpu_id: int,
    original_bitrate: int,
    fonts_dir: Optional[str],
    render_start: Optional[float] = None,
) -> list[str]:
    subtitle_filter = wrapper._build_hard_embed_subtitle_filter(
        subtitle_ext=subtitle_path.suffix.lower(),
        processed_subtitle=subtitle_path,
        fonts_dir=fonts_dir,
    )
    # Libass sees the same global timestamps and complete events as a single
    # pass. Clipping ASS loses centisecond precision and restarts animations.
    fps = (window.end_frame - window.start_frame) / window.duration
    subtitle_filter = f"{subtitle_filter},trim=start={window.start:.9f},setpts=PTS-STARTPTS"
    cmd = wrapper._build_hard_embed_ffmpeg_command(
        video_path=video_path,
        output_path=output_path,
        vf=subtitle_filter,
        video_codec=video_codec,
        audio_codec="copy",
        crf=crf,
        preset=preset,
        gpu_id=gpu_id,
        original_bitrate=original_bitrate,
    )
    audio_index = cmd.index("-c:a")
    del cmd[audio_index:audio_index + 2]
    movflags_index = cmd.index("-movflags")
    cmd.insert(movflags_index, "-an")
    # Seek one frame early so microsecond seek rounding cannot discard the
    # boundary frame. trim discards the extra frame on the original clock.
    input_option_index = cmd.index("-i")
    cmd[input_option_index:input_option_index] = [
        "-copyts", "-ss",
        f"{max(0, (window.start if render_start is None else render_start) - 1 / fps):.9f}",
    ]
    input_path_index = cmd.index(str(video_path))
    cmd[input_path_index + 1:input_path_index + 1] = [
        "-frames:v", str(window.end_frame - window.start_frame),
    ]
    return cmd


def _encode_chunk(
    wrapper,
    *,
    video_path: Path,
    subtitle_path: Path,
    output_path: Path,
    window: ChunkWindow,
    video_codec: str,
    crf: int,
    preset: str,
    original_bitrate: int,
    fonts_dir: Optional[str],
    max_nvenc_sessions: int,
    render_start: float,
) -> None:
    from .ffmpeg_wrapper import _nvenc_manager

    _nvenc_manager.init(max_per_gpu=max_nvenc_sessions)
    if not _nvenc_manager.acquire(window.gpu_id, timeout=600):
        raise RuntimeError(f"GPU {window.gpu_id} 获取 NVENC 会话超时")
    try:
        cmd = _make_video_only_command(
            wrapper,
            video_path=video_path,
            subtitle_path=subtitle_path,
            output_path=output_path,
            window=window,
            video_codec=video_codec,
            crf=crf,
            preset=preset,
            gpu_id=window.gpu_id,
            original_bitrate=original_bitrate,
            fonts_dir=fonts_dir,
            render_start=render_start,
        )
        _run_ffmpeg(cmd, label=f"#{window.index}")
        if not output_path.exists() or output_path.stat().st_size <= 0:
            raise RuntimeError(f"分块 #{window.index} 没有生成有效视频")
    finally:
        _nvenc_manager.release(window.gpu_id)


def embed_subtitle_hard_chunked(
    wrapper,
    *,
    video_path: Path,
    subtitle_path: Path,
    output_path: Path,
    video_codec: str,
    audio_codec: str,
    crf: int,
    preset: str,
    gpu_devices: Sequence[int],
    fonts_dir: Optional[str] = None,
    subtitle_style: Optional[str] = None,
    style_dir: Optional[str] = None,
    reference_height: int = 720,
    max_nvenc_sessions: int = 1,
    progress_callback: Optional[Callable[[str, str], None]] = None,
) -> bool:
    """并行编码视频块，concat 后只复用一次原始音频。"""
    if not gpu_devices:
        raise ValueError("分块并行至少需要一张 GPU")
    if max_nvenc_sessions < 1:
        raise ValueError("max_nvenc_sessions 必须至少为 1")
    if audio_codec not in {"copy", "aac", "libfdk_aac"}:
        raise ValueError(f"分块嵌字暂不支持音频编码器: {audio_codec}")
    if not video_path.exists() or not subtitle_path.exists():
        raise FileNotFoundError("分块嵌字输入文件不存在")
    phase_start = time.monotonic()
    _require_constant_frame_rate(video_path)
    info = wrapper.get_video_info(video_path)
    if not info or not info.get("video"):
        raise RuntimeError("无法读取分块嵌字源视频信息")
    duration = float(info.get("duration", 0))
    fps = float(info["video"].get("fps", 0))
    source_frame_count = _probe_video_frame_count(video_path)
    # Fill up to four existing NVENC slots per idle card for long videos;
    # process startup is not worthwhile for multiple sub-minute chunks.
    workers_per_gpu = min(4, max_nvenc_sessions)
    useful_workers = max(len(gpu_devices), int(source_frame_count / fps / 60))
    worker_gpus = (list(gpu_devices) * workers_per_gpu)[:useful_workers]
    windows = plan_chunk_windows(source_frame_count, fps, worker_gpus)
    if len(windows) < 2:
        raise RuntimeError("源视频不足以形成多个有效分块")
    logger.info("分块嵌字探测: %.3fs | %d 帧 | %.6ffps | %d 块 | GPU %s",
                time.monotonic() - phase_start, source_frame_count, fps, len(windows), worker_gpus)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Keep ASS handling identical to the single-piece path.  In particular,
    # this applies the configured resolution scaling and font-aware wrapping
    # before every worker reuses the complete source-clock subtitle file.
    processed_subtitle = subtitle_path
    subtitle_cleanup: list[str] = []
    if subtitle_style and subtitle_path.suffix.lower() == ".ass":
        processed_subtitle, subtitle_cleanup = wrapper._prepare_hard_embed_ass_subtitle(
            video_path=video_path,
            subtitle_path=subtitle_path,
            subtitle_style=subtitle_style,
            style_dir=style_dir,
            fonts_dir=fonts_dir,
            reference_height=reference_height,
        )

    with ExitStack() as cleanup_stack:
        if subtitle_cleanup:
            cleanup_stack.callback(
                wrapper._cleanup_hard_embed_temp_files,
                temp_files_to_cleanup=subtitle_cleanup,
            )
        original_bitrate = int(info.get("bit_rate", 0))
        render_starts = _subtitle_render_starts(processed_subtitle, windows)
        with tempfile.TemporaryDirectory(prefix=f".{output_path.stem}.chunks-", dir=output_path.parent) as temp_dir:
            temp_root = Path(temp_dir)
            chunk_paths: list[Path] = []
            for window in windows:
                chunk_paths.append(temp_root / f"chunk-{window.index}{output_path.suffix}")

            # Keep the real container suffix so FFmpeg can infer the muxer; the
            # previous ``final.mp4.part`` form is rejected by FFmpeg without ``-f``.
            partial_output = output_path.with_name(f".{output_path.stem}.part{output_path.suffix}")
            partial_output.unlink(missing_ok=True)

            if progress_callback:
                progress_callback(f"0% | {len(windows)} 块并行", "开始分块嵌字")
            phase_start = time.monotonic()
            # Consumer NVENC drivers often enforce a host-wide session cap
            # (observed as ``incompatible client key`` even when each card is
            # below its per-card limit). Keep four workers/card as the target,
            # but queue beyond two cards so a fan-out cannot fail halfway.
            max_parallel_encodes = min(
                len(windows), max(len(gpu_devices), workers_per_gpu * 2)
            )
            logger.info("分块并发上限: %d (GPU=%d, 每卡=%d)",
                        max_parallel_encodes, len(gpu_devices), workers_per_gpu)
            with ThreadPoolExecutor(max_workers=max_parallel_encodes, thread_name_prefix="vat-embed") as executor:
                futures = [
                    executor.submit(
                        _encode_chunk,
                        wrapper,
                        video_path=video_path,
                        subtitle_path=processed_subtitle,
                        output_path=chunk_paths[index],
                        window=window,
                        video_codec=video_codec,
                        crf=crf,
                        preset=preset,
                        original_bitrate=original_bitrate,
                        fonts_dir=fonts_dir,
                        max_nvenc_sessions=max_nvenc_sessions,
                        render_start=render_starts[index],
                    )
                    for index, window in enumerate(windows)
                ]
                for index, future in enumerate(as_completed(futures), 1):
                    future.result()
                    if progress_callback:
                        progress_callback(f"{index / len(futures) * 50:.0f}%", "分块编码完成")
            logger.info("分块嵌字并行编码: %.3fs", time.monotonic() - phase_start)

            concat_list = temp_root / "concat.ffconcat"
            concat_list.write_text(
                "ffconcat version 1.0\n" + "".join(f"file '{_quote_concat_path(path)}'\n" for path in chunk_paths),
                encoding="utf-8",
            )
            # Concatenate and attach audio in one pass; writing and rereading a
            # full intermediate video makes long-video I/O an avoidable cost.
            mux_command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat_list), "-i", str(video_path),
                "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy",
                "-c:a", audio_codec, "-movflags", "+faststart", str(partial_output),
            ]
            phase_start = time.monotonic()
            _run_ffmpeg(mux_command, label="concat-audio-mux")
            logger.info("分块嵌字拼接及音频封装: %.3fs", time.monotonic() - phase_start)

    if not partial_output.exists() or partial_output.stat().st_size <= 0:
        partial_output.unlink(missing_ok=True)
        raise RuntimeError("分块嵌字最终输出为空")
    try:
        final_info = wrapper.get_video_info(partial_output)
        duration_ok = bool(
            final_info
            and abs(float(final_info.get("duration", 0)) - duration) <= max(0.1, 1.5 / fps)
        )
    except Exception as exc:
        partial_output.unlink(missing_ok=True)
        raise RuntimeError("分块嵌字输出时长无法校验") from exc
    if not duration_ok:
        partial_output.unlink(missing_ok=True)
        raise RuntimeError("分块嵌字输出时长校验失败")
    try:
        output_frame_count = _probe_video_frame_count(partial_output)
    except Exception as exc:
        partial_output.unlink(missing_ok=True)
        raise RuntimeError("分块嵌字输出帧数无法校验") from exc
    if output_frame_count != source_frame_count:
        partial_output.unlink(missing_ok=True)
        raise RuntimeError(
            f"分块嵌字输出帧数校验失败: source={source_frame_count}, output={output_frame_count}"
        )
    os.replace(partial_output, output_path)
    if progress_callback:
        progress_callback("100%", "分块嵌字完成")
    return True
