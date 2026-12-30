"""“快捷翻译”页面背后的逻辑：提交一个本地视频，查看进行到哪一步，出错时说清原因。

步骤里永远没有投稿。同一个视频再次提交时，只重做受新选择影响的步骤。
"""

import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import Config
from ..database import Database
from ..downloaders.local import local_video_id
from ..models import SourceType, TaskStep
from ..pipeline.executor import create_video_from_source
from ..utils.logger import setup_logger
from .translation_service import explain, provider_by_url

logger = setup_logger("quick_translate")

SUBTITLE_STEPS = ("download", "whisper", "split", "optimize", "translate")
VIDEO_STEPS = SUBTITLE_STEPS + ("embed",)

LANGUAGES = (("", "自动判断"), ("ja", "日语"), ("en", "英语"), ("ko", "韩语"), ("zh", "中文"), ("yue", "粤语"),
             ("fr", "法语"), ("de", "德语"), ("es", "西班牙语"), ("ru", "俄语"), ("th", "泰语"), ("vi", "越南语"))

_STEP_NAMES = {
    "download": "准备视频", "whisper": "听写视频里的话", "split": "整理句子", "optimize": "整理句子",
    "translate": "翻译成中文", "embed": "把字幕放进视频",
}


_BUSY = "这个视频正在处理，请等它完成。"
_ACTIVE = ("pending", "running")
_submitting = threading.Lock()  # 两个网页同时提交时排队，后来的不能改掉前一个的选项


class QuickError(ValueError):
    """提交不了，消息直接给使用者看。"""


def submit(db: Database, jobs, config: Config, source: Path, title: str, language: str,
           translate: bool, burn: bool) -> str:
    """登记并开始处理一个视频，返回视频编号。"""
    video_id = local_video_id(source, db)
    options = {"language": language, "translate": translate, "burn": burn}
    with _submitting:
        existing = db.get_video(video_id)
        problem = ("没有这种语言。" if language not in dict(LANGUAGES)
                   else "还没有设置翻译服务。可以先设置，或者选“只要原文字幕”。" if translate and not config.llm.is_available()
                   else _BUSY if active_job(jobs, video_id)
                   else "")
        if problem:
            if existing is None or Path(existing.source_url) != source:
                source.unlink()  # 再次提交时会重新上传，这一份不会再用到
            raise QuickError(problem)
        if existing is None or not Path(existing.source_url).exists():
            create_video_from_source(str(source), db, SourceType.LOCAL, title=title)
        else:
            if Path(existing.source_url) != source:
                source.unlink()  # 同一个视频已经有一份，不重复占用磁盘
            db.update_video(video_id, title=title)  # 使用者会按刚才选的文件名找它
            _reset_affected_steps(db, video_id, (existing.metadata or {}).get("quick") or {}, options)
            _redo_missing(db, video_id, options)
        db.patch_metadata(video_id, {"quick": options})
        _run(jobs, video_id, options)
    return video_id


def resume(db: Database, jobs, video_id: str) -> None:
    """从没有完成的步骤接着处理；成品被删掉时重新做出来。"""
    with _submitting:
        video = db.get_video(video_id)
        if video is None:
            raise QuickError("找不到这个视频，可能已经删除。")
        if active_job(jobs, video_id):
            return
        options = (video.metadata or {}).get("quick") or {}
        _redo_missing(db, video_id, options)
        _run(jobs, video_id, options)


def stop(jobs, video_id: str, timeout: float = 5) -> bool:
    """停止处理。返回是否已经停下或正在停下。刚提交的任务要等一两秒才有进程可以停。"""
    deadline = time.monotonic() + timeout
    while job := active_job(jobs, video_id):
        if job.cancel_requested or jobs.cancel_job(job.job_id):
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.2)
    return True


def _run(jobs, video_id: str, options: Dict[str, Any]) -> None:
    from ..web.jobs import JobConflictError
    try:
        jobs.submit_process_job(video_ids=[video_id], steps=list(_steps(options)))
    except JobConflictError as exc:
        raise QuickError(_BUSY) from exc


def _steps(options: Dict[str, Any]) -> tuple:
    return VIDEO_STEPS if options.get("burn", True) else SUBTITLE_STEPS


def _redo_missing(db: Database, video_id: str, options: Dict[str, Any]) -> None:
    """记录说做完了、文件却不在时，从能重新做出它的那一步开始。"""
    if (db.get_video(video_id).metadata or {}).get("no_speech"):
        return
    missing = _missing(db.storage.video_dir(video_id), options)
    if "original" in missing:
        db.invalidate_downstream_tasks(video_id, TaskStep.DOWNLOAD)
    elif "subtitle" in missing:
        db.invalidate_downstream_tasks(video_id, TaskStep.SPLIT)
    elif "video" in missing:
        db.invalidate_downstream_tasks(video_id, TaskStep.TRANSLATE)


def _reset_affected_steps(db: Database, video_id: str, old: Dict[str, Any], new: Dict[str, Any]) -> None:
    if old.get("language") != new["language"]:
        db.invalidate_downstream_tasks(video_id, TaskStep.DOWNLOAD)
    elif old.get("translate") != new["translate"]:
        db.invalidate_downstream_tasks(video_id, TaskStep.WHISPER)


def describe(db: Database, jobs, config: Config, video_id: str, history: Optional[list] = None) -> Optional[Dict[str, Any]]:
    """给页面看的状态。state 为 running、done 或 stopped。history 是最近的任务，一次看很多视频时只查一遍。"""
    video = db.get_video(video_id)
    if video is None:
        return None
    metadata = video.metadata or {}
    options = metadata.get("quick") or {}
    steps = _steps(options)
    job = _latest_job(jobs, video_id, history)
    tasks = {}
    for task in db.get_tasks(video_id):  # 按时间排列，后面的是最新一次
        tasks[task.step.value] = task
    finished = all(step in tasks and tasks[step].status.value in ("completed", "skipped") for step in steps)
    running = bool(job) and job.status.value in _ACTIVE
    directory = db.storage.video_dir(video_id)
    connected = db.storage.state() == "ready"
    lost = finished and connected and not metadata.get("no_speech") and _missing(directory, options)
    result: Dict[str, Any] = {
        "id": video_id,
        "title": video.title or "未命名视频",
        "options": options,
        "state": "running" if running else "done" if finished and not lost else "stopped",
        "percent": 0, "message": "", "files": [], "problem": None,
    }
    if running:
        current = next((step for step in steps if step not in tasks
                        or tasks[step].status.value not in ("completed", "skipped")), steps[-1])
        shown = [name for name in dict.fromkeys(_STEP_NAMES[step] for step in _visible(steps, options))]
        name = _STEP_NAMES[current]
        position = shown.index(name) + 1 if name in shown else len(shown)
        result["percent"] = max(1, min(99, int(job.progress * 100)))
        result["message"] = "正在停止…" if job.cancel_requested else f"第 {position} 步，共 {len(shown)} 步：{name}"
        if not job.cancel_requested and _retrying_translation(jobs, job):
            result["message"] += "。连不上翻译服务，正在重试，请检查电脑能不能正常上网"
    elif lost:
        result["problem"] = {"can_continue": True, "continue_label": "补做", "action": None, "detail": "",
                             "message": "处理好的文件不在了，可能被删除或移走了。点“补做”重新生成。"}
    elif finished:
        result["percent"] = 100
        if metadata.get("no_speech"):
            result["message"] = "视频里没有听到人说话，所以没有字幕。"
        elif not connected:
            result["message"] = "已经处理好，但存放视频的文件夹暂时打不开。如果它在移动硬盘里，请先接好。"
        else:
            result["message"] = "完成"
            result["files"] = _files(directory, options)
    else:
        result["problem"] = {"can_continue": True} | _problem(config, job, tasks, steps, jobs)
    return result


def recent(db: Database, jobs, config: Config, limit: int = 10) -> List[Dict[str, Any]]:
    """最近用这个页面处理过的视频。"""
    videos = [video for video in db.list_videos() if (video.metadata or {}).get("quick")]
    videos.sort(key=lambda video: str(video.updated_at or video.created_at or ""), reverse=True)
    jobs._refresh_stale_running_jobs()
    history = jobs.list_jobs(limit=200)
    return [describe(db, jobs, config, video.id, history) for video in videos[:limit]]


def _retrying_translation(jobs, job) -> bool:
    """最近一行日志是翻译服务连不上：重试成功后会有新的日志。"""
    lines = [line for line in jobs.get_log_content(job.job_id, tail_lines=3) if line.strip()]
    return bool(lines) and bool(re.search(r"LLM 瞬态错误.*(APIConnectionError|APITimeoutError)", lines[-1]))


def _visible(steps, options) -> List[str]:
    """不翻译时，整理和翻译两步瞬间就过，不显示给使用者。"""
    return [step for step in steps if options.get("translate", True) or step not in ("split", "optimize", "translate")]


def _latest_job(jobs, video_id: str, history: Optional[list] = None):
    if history is None:
        jobs._refresh_stale_running_jobs()
        history = jobs.list_jobs(limit=200)
    return next((job for job in history if job.task_type == "process" and video_id in job.video_ids), None)


def active_job(jobs, video_id: str):
    """正在处理这个视频的任务，包括已经提交、还没有启动的。"""
    job = _latest_job(jobs, video_id)
    return job if job and job.status.value in _ACTIVE else None


def file_for(directory: Path, kind: str) -> Optional[Path]:
    path = directory / {"video": "final.mp4", "subtitle": "translated.srt", "original": "original.srt"}[kind]
    return path if path.is_file() and path.stat().st_size else None


def _missing(directory: Path, options: Dict[str, Any]) -> set:
    """按选项应该有、实际不在的文件。"""
    wanted = {"original", "subtitle"} | ({"video"} if options.get("burn", True) else set())
    return {kind for kind in wanted if file_for(directory, kind) is None}


def _files(directory: Path, options: Dict[str, Any]) -> List[Dict[str, str]]:
    translated = options.get("translate", True)
    wanted = [("video", "下载带字幕的视频")] if options.get("burn", True) else []
    wanted += [("subtitle", "下载双语字幕"), ("original", "下载原文字幕")] if translated else [("subtitle", "下载原文字幕")]
    return [{"kind": kind, "label": label} for kind, label in wanted if file_for(directory, kind)]


def download_name(title: str, kind: str, translated: bool) -> str:
    """下载时的文件名：保留原视频的名字，去掉系统不允许的字符。"""
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", title).strip(" .")[:80] or "视频"
    if kind == "video":
        return f"{stem}（{'中文' if translated else '原文'}字幕）.mp4"
    return f"{stem}（{'双语' if translated and kind == 'subtitle' else '原文'}字幕）.srt"


_REPAIR = {"label": "检查并修复", "url": "/start?repair=1"}
_NOT_FIXABLE = {}  # 再试也不会成功，不显示“继续”
_TRANSLATION = {"label": "设置翻译服务", "url": "/start#translation"}

# 处理失败的原因，按顺序匹配；说明里不出现程序内部的名词
_FAILURES = (
    (r"进程异常终止|owner 已退出|缺少有效 PID|步骤未完成或缺少任务记录", "上次没有处理完就停下了。点“继续”接着处理，已经完成的部分不会重做。", None),
    (r"split LLM 配置不完整|LLM 配置不完整: api_key", "还没有设置翻译服务，或者设置不完整。", _TRANSLATION),
    (r"空间不足|no space left|磁盘空间|errno 28", "磁盘满了。请清理一些文件，然后点“继续”。", None),
    (r"存储没有连接|存储长时间没有恢复|目录不存在或为空", "找不到存放视频的文件夹。如果视频在移动硬盘里，请先接好，然后点“继续”。", None),
    (r"Whisper 模型加载失败|识别模型", "语音识别模型不完整。点“检查并修复”会自动补齐。", _REPAIR),
    (r"does not contain any stream|没有音频|无音频|audio stream|Stream map .*a.* matches no streams", "这个视频没有声音，无法生成字幕。", _NOT_FIXABLE),
    (r"Invalid data found|moov atom not found|本地视频文件不存在|无法读取(音频|视频)时长|不支持的视频格式", "这个视频打不开，文件可能不完整。请换一个能正常播放的文件。", _NOT_FIXABLE),
    (r"out of memory|MemoryError|bad allocation|Cannot allocate memory", "电脑的内存不够。请关掉一些程序，然后点“继续”。", None),
    (r"ffmpeg.*(未安装|不在 PATH)", "程序文件不完整。请重新运行安装程序，视频和设置都会保留。", None),
)
_NO_NETWORK = re.compile(r"connection error|timed? ?out|APIConnectionError|connect(ion)? (failed|refused|reset)", re.IGNORECASE)


def _problem(config: Config, job, tasks, steps, jobs) -> Dict[str, Any]:
    failed = next((tasks[step] for step in steps if step in tasks and tasks[step].status.value == "failed"), None)
    detail = "\n".join(filter(None, [failed.error_message if failed else "", job.error if job else ""]))
    log = "\n".join(line for line in jobs.get_log_content(job.job_id, tail_lines=60)
                    if "配置不完整，部分功能" not in line) if job else ""  # 每次启动都有的提示，不是失败原因
    if job and job.status.value == "cancelled":
        return {"message": "已停止。点“继续”接着处理，已经完成的部分不会重做。", "action": None, "detail": ""}
    for text in (detail, log):
        for pattern, message, action in _FAILURES:
            if re.search(pattern, text, re.IGNORECASE):
                return {"message": message, "action": action or None, "detail": detail or text[-2000:],
                        "can_continue": action is not _NOT_FIXABLE}
        if failed is None or failed.step.value not in ("split", "optimize", "translate"):
            continue
        translation = explain(text, provider_by_url(config.llm.base_url))
        if translation:
            return {"message": str(translation), "action": translation.action, "detail": detail}
        if _NO_NETWORK.search(text):
            return {"message": "连不上翻译服务。请检查电脑能不能正常上网，然后点“继续”。", "action": None, "detail": detail}
    if job is None:
        return {"message": "还没有开始处理。点“继续”开始。", "action": None, "detail": ""}
    return {"message": "处理没有完成。点“继续”再试一次；仍然不行，请点“检查并修复”。", "action": _REPAIR,
            "detail": detail or log[-2000:]}
