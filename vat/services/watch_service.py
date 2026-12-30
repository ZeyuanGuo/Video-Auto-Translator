"""
Watch 模式服务

持续监控指定的 YouTube Playlist，发现新视频后自动提交处理任务。

核心职责：
- 定期同步 playlist，发现新增视频
- 过滤已有 pending/running task 或 unavailable 的视频
- 检查上一轮失败的视频，纳入重试列表
- 通过子进程执行 `vat process` 处理新视频
- 在 watch_sessions / watch_rounds 表中追踪状态

不负责：
- 实际的视频处理（由 vat process 子进程执行）
- GPU 选择（由 vat process 内部的 auto 选择处理）
"""

import json
import os
import re
import signal
import time
import uuid
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Set, Tuple

from ..config import Config
from .. import db_engine
from ..database import Database, _process_identity
from ..downloaders.youtube import is_restricted_youtube_entry
from ..models import (
    TaskStatus,
    DEFAULT_STAGE_SEQUENCE,
    TaskStep,
    expand_stage_group,
    is_task_status_satisfied,
)
from ..services.playlist_service import PlaylistService
from ..services.process_job_submitter import (
    build_process_job_reconciler,
    build_process_job_submitter,
)
from ..utils import process
from ..utils.logger import setup_logger

logger = setup_logger("watch_service")

# 断网、超时、对方服务 5xx、上传通道被占用：恢复后重试就能成功，与视频或设置有问题的失败区分开
_TEMPORARY_FAILURE = re.compile(
    r"timed? ?out|connection ?(error|reset|refused|aborted)|max retries exceeded|eof occurred"
    r"|name resolution|getaddrinfo|network is unreachable|网络错误持续|bytes read, \d+ more expected|InternalServerError|RateLimitError"
    r"|upstream stream ended|(error code:|http error) 5\d\d|获取资源锁", re.IGNORECASE)
_TEMPORARY_RETRY_FACTOR = 16  # 默认 3 次 × 16，每 30 分钟检查一次时约为一天


class WatchService:
    """
    Watch 模式主服务
    
    Args:
        config: VAT 配置
        db: 数据库实例
        playlist_ids: 要监控的 playlist ID 列表
        interval_minutes: 轮询间隔（分钟）
        stages: 处理阶段（逗号分隔字符串，如 "all"）
        gpu_device: GPU 设备选择（如 "auto", "cuda:0"）
        concurrency: 并发处理数
        force: 是否强制重处理
        fail_fast: 失败时是否停止
        once: 是否仅运行一次
    """
    
    def __init__(
        self,
        config: Config,
        db: Database,
        playlist_ids: List[str],
        interval_minutes: int = 60,
        stages: str = "all",
        gpu_device: str = "auto",
        concurrency: int = 1,
        force: bool = False,
        fail_fast: bool = False,
        once: bool = False,
        process_job_submitter: Optional[Callable[..., Optional[str]]] = None,
        process_job_reconciler: Optional[Callable[[], None]] = None,
    ):
        self.config = config
        self.db = db
        self.playlist_service = PlaylistService(db, config)
        self.playlist_ids = playlist_ids
        self.interval_minutes = interval_minutes
        self.stages = stages
        self.gpu_device = gpu_device
        self.concurrency = concurrency
        self.force = force
        self.fail_fast = fail_fast
        self.once = once
        
        self._session_id: Optional[str] = None
        self._round_number = 0
        self._stop_requested = False
        self._pid = os.getpid()
        
        # 追踪每个视频的重试次数（跨轮次累计）
        self._retry_counts: Dict[str, int] = {}
        self._max_retries = config.watch.max_retries
        self._max_new_per_round = config.watch.max_new_videos_per_round
        
        # 追踪本 session 已提交的视频 ID（用于限定 retry 范围）
        # retry 只重试本 session 提交过的视频，不扫描全量 playlist 历史失败
        self._session_submitted_ids: Set[str] = set()
        # Candidates whose job submission failed. Keep them local to this
        # session so a transient submitter/worker failure is retried even
        # though playlist sync has already persisted the membership.
        self._pending_submission_ids: Set[str] = set()
        self._round_blocked: Dict[str, str] = {}
        
        # 安全上限：当 max_new_per_round=0（不限制）时的硬上限
        # 防止首次 sync 或异常情况一次提交数千视频
        self._safety_cap = 50
        self._process_job_submitter = process_job_submitter or build_process_job_submitter(config)
        self._process_job_reconciler = (
            process_job_reconciler or build_process_job_reconciler(
                str(db.db_path), str(getattr(db, "output_base_dir", "") or ""))
        )
    
    def run(self):
        """
        运行 Watch 主循环
        
        流程：
        1. 检测是否已有同 playlist 的 running session
        2. 创建 session 记录
        3. 循环：sync → filter → submit → sleep
        4. 退出时更新 session 状态
        """
        previous_handlers = {}
        try:
            for signum in (signal.SIGTERM, signal.SIGHUP):
                previous_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, lambda _signum, _frame: self.stop())
        except (ValueError, OSError):
            # Unit tests or embedded callers may not run on the main thread.
            pass
        
        try:
            # Startup failures must restore handlers too; otherwise a caller
            # that catches the conflict keeps Watch's SIGTERM handler installed.
            self._check_existing_sessions()
            self._restore_previous_session_candidates()
            self._session_id = str(uuid.uuid4())[:8]
            self._create_session()

            logger.info(
                f"Watch 启动 (session={self._session_id}, "
                f"playlists={self.playlist_ids}, "
                f"interval={self.interval_minutes}min, "
                f"stages={self.stages}, once={self.once})"
            )

            while not self._stop_requested:
                self._round_number += 1
                round_start = datetime.now()
                
                logger.info(f"=== Watch 第 {self._round_number} 轮 ===")
                
                total_new = 0
                total_jobs = 0
                
                for pl_id in self.playlist_ids:
                    if self._stop_requested:
                        break
                    try:
                        new_count, job_count = self._process_playlist(pl_id)
                        total_new += new_count
                        total_jobs += job_count
                    except Exception as e:
                        logger.error(f"处理 playlist {pl_id} 出错: {e}")
                        self._record_round_error(pl_id, str(e))
                
                # 更新 session 统计
                self._update_session_stats(total_new, total_jobs)
                
                round_elapsed = (datetime.now() - round_start).total_seconds()
                logger.info(
                    f"第 {self._round_number} 轮完成: "
                    f"发现 {total_new} 个新视频, 提交 {total_jobs} 个任务, "
                    f"耗时 {round_elapsed:.0f}s"
                )
                
                if self.once:
                    logger.info("单次模式，退出")
                    break
                if self._stop_requested:
                    break
                
                # 计算下次检查时间并等待
                next_check = datetime.now() + timedelta(minutes=self.interval_minutes)
                self._update_session_next_check(next_check)
                
                logger.info(f"下次检查: {next_check.strftime('%H:%M:%S')}（{self.interval_minutes} 分钟后）")
                
                # 可中断的等待
                wait_seconds = self.interval_minutes * 60
                for _ in range(wait_seconds):
                    if self._stop_requested:
                        break
                    time.sleep(1)
            
        except KeyboardInterrupt:
            logger.info("收到中断信号，停止 Watch")
        except Exception as e:
            logger.error(f"Watch 异常退出: {e}")
            self._update_session_error(str(e))
            raise
        finally:
            self._finalize_session()
            for signum, handler in previous_handlers.items():
                try:
                    signal.signal(signum, handler)
                except (ValueError, OSError):
                    pass
    
    def stop(self):
        """请求停止 Watch（可从其他线程调用）"""
        self._stop_requested = True
    
    # ========== Playlist 处理 ==========
    
    def _process_playlist(self, playlist_id: str) -> Tuple[int, int]:
        """
        处理单个 playlist：同步、发现新视频、提交任务
        
        Returns:
            (new_videos_found, jobs_submitted)
        """
        round_started_at = datetime.now()
        self._round_blocked.clear()
        
        # 1. 验证 playlist 存在
        pl = self.playlist_service.get_playlist(playlist_id)
        if not pl:
            logger.warning(f"Playlist 不存在: {playlist_id}，跳过")
            return 0, 0
        
        logger.info(f"同步 playlist: {pl.title} ({playlist_id})")
        
        # 2. 同步 playlist（增量获取新视频列表）
        try:
            sync_result = self.playlist_service.sync_playlist(
                playlist_url=pl.source_url,
                auto_add_videos=True,
                # New-video discovery must not depend on per-video mweb/PO
                # token requests. Date enrichment is an optional later pass.
                fetch_upload_dates=bool(getattr(self.config.watch, "fetch_upload_dates", False)),
                target_playlist_id=playlist_id,
            )
            imported_video_ids = sync_result.new_videos
            new_video_ids = sync_result.watch_new_videos
            logger.info(
                f"同步完成: 数据库新增 {len(imported_video_ids)} 个条目，"
                f"位于已知最新视频之前的候选 {len(new_video_ids)} 个, "
                f"总计 {sync_result.total_videos} 个"
            )
        except Exception as e:
            logger.error(f"同步 playlist {playlist_id} 失败: {e}")
            # 由 run() 的 playlist 边界统一记录失败 round，避免同一
            # 次同步异常同时写入两条重复错误记录。
            raise

        if self._stop_requested:
            self._record_round(playlist_id, round_started_at)
            return 0, 0
        
        # 3. 从新增视频中筛选可处理的（排除 unavailable、running 等）
        playlist_video_ids = set(imported_video_ids + sync_result.existing_videos)
        pl = self.playlist_service.get_playlist(playlist_id)
        metadata = dict(pl.metadata or {})
        durable_candidates = metadata.get('watch_pending_video_ids', [])
        pending_candidates = []
        for video_id in durable_candidates:
            video = self.db.get_video(video_id)
            if not video:
                # Intent is saved before membership, so this can be a valid
                # interrupted sync. Retain it until the source returns again.
                pending_candidates.append(video_id)
                continue
            if (video.metadata or {}).get('unavailable') or self._is_restricted_video(video):
                continue
            tasks = [self._get_latest_task(video_id, step) for step in self._target_steps()]
            if all(task and is_task_status_satisfied(task['status']) for task in tasks):
                continue
            pending_candidates.append(video_id)
        if pending_candidates != durable_candidates:
            metadata['watch_pending_video_ids'] = pending_candidates
            self.db.update_playlist(playlist_id, metadata=metadata)
        initial_candidates = list(
            dict.fromkeys(
                new_video_ids
                + [video_id for video_id in pending_candidates if video_id in playlist_video_ids]
                + sorted(self._pending_submission_ids & playlist_video_ids)
            )
        )
        processable = self._get_processable_videos(initial_candidates)
        recovered_ids = set(pending_candidates) - set(new_video_ids)
        
        # 4. 从本 session 之前提交过的视频中查找重试候选
        # 关键设计：只重试本 session 提交过且失败的视频，
        # 不扫描全量 playlist 历史，避免首轮/误触时重处理数千视频
        # Session state spans all monitored playlists. A retry must keep its
        # actual playlist context rather than being claimed by the next one.
        session_submitted_list = sorted(self._session_submitted_ids & playlist_video_ids)
        retry_ids = self._get_retry_candidates(session_submitted_list) if session_submitted_list else []
        
        # 5. 合并：新视频 + 重试视频（去重）
        retry_id_set = set(retry_ids)
        all_candidates = list(dict.fromkeys(processable + retry_ids))
        
        new_count = len([
            v for v in all_candidates
            if v not in retry_id_set and v not in recovered_ids
        ])
        retry_count = len(all_candidates) - new_count
        
        # 6. 应用数量限制
        effective_limit = self._max_new_per_round if self._max_new_per_round > 0 else self._safety_cap
        if len(all_candidates) > effective_limit:
            logger.warning(
                f"候选视频 {len(all_candidates)} 个超过限制 {effective_limit}，截断。"
                f"（新增={new_count}, 重试={retry_count}）"
            )
            # Sync has already persisted these memberships. Keep the omitted
            # tail in the existing durable queue so later rounds/restarts
            # need not rediscover it above the playlist high-water mark.
            self._pending_submission_ids.update(all_candidates[effective_limit:])
            all_candidates = all_candidates[:effective_limit]
            # 重新计算截断后的计数
            new_count = len([
                v for v in all_candidates
                if v not in retry_id_set and v not in recovered_ids
            ])
            retry_count = len(all_candidates) - new_count
        
        if not all_candidates:
            blocked_error = '\n'.join(self._round_blocked.values()) or None
            if blocked_error:
                logger.warning("Playlist %s: %s", playlist_id, blocked_error)
            else:
                logger.info(f"Playlist {playlist_id}: 无需处理的视频")
            self._record_round(
                playlist_id=playlist_id,
                started_at=round_started_at,
                new_videos_found=0,
                retry_video_ids=sorted(self._pending_submission_ids & playlist_video_ids),
                error=blocked_error,
            )
            return 0, 0
        
        logger.info(
            f"Playlist {playlist_id}: {new_count} 个新视频 + {retry_count} 个重试"
        )
        
        # 8. 提交处理任务
        failed_retry_ids = [
            video_id for video_id in all_candidates
            if video_id in retry_id_set and self._has_failed_requested_step(video_id)
        ]
        job_id = self._submit_process_job(all_candidates, playlist_id)
        
        # Only a confirmed job owns these videos. Failed submission remains a
        # pending candidate for the next round instead of disappearing from
        # Watch forever.
        if job_id:
            self._session_submitted_ids.update(all_candidates)
            self._pending_submission_ids.difference_update(all_candidates)
        else:
            self._pending_submission_ids.update(all_candidates)
        
        # 更新重试计数
        if job_id:
            for vid in failed_retry_ids:
                self._retry_counts[vid] = self._retry_counts.get(vid, 0) + 1
        
        # 9. 记录本轮状态
        self._record_round(
            playlist_id=playlist_id,
            started_at=round_started_at,
            new_videos_found=new_count,
            jobs_submitted=1 if job_id else 0,
            submitted_video_ids=all_candidates if job_id else [],
            submitted_job_ids=[job_id] if job_id else [],
            # Persist failed submissions in the existing retry column as a
            # durable queue; otherwise a playlist high-water mark can make
            # them disappear after Watch restarts.
            retry_video_ids=(
                list(dict.fromkeys(
                    (failed_retry_ids if job_id else all_candidates)
                    + sorted(self._pending_submission_ids & playlist_video_ids)
                ))
            ),
            error='\n'.join(self._round_blocked.values()) or None,
        )
        
        return new_count, 1 if job_id else 0
    
    # ========== 视频筛选 ==========

    def _target_steps(self) -> List[TaskStep]:
        """Resolve the stages this session actually submits.

        Watch may intentionally run only a prefix or a selected subset of the
        pipeline.  Filtering against every stage would make a partial watch
        session submit the same video on every round.  Keep the resolution in
        one place so processable and retry candidates use the same contract as
        the submitted job.
        """
        if not self.stages or self.stages.strip().lower() == "all":
            return list(DEFAULT_STAGE_SEQUENCE)

        resolved: List[TaskStep] = []
        seen: Set[TaskStep] = set()
        for raw_name in self.stages.split(","):
            name = raw_name.strip()
            if not name:
                continue
            for step in expand_stage_group(name):
                if step not in seen:
                    seen.add(step)
                    resolved.append(step)
        if not resolved:
            raise ValueError(f"Watch stages 不能为空: {self.stages!r}")
        return [step for step in DEFAULT_STAGE_SEQUENCE if step in seen]
    
    def _get_processable_videos(self, video_ids: List[str]) -> List[str]:
        """
        从视频列表中筛选出可以提交处理的视频
        
        排除条件：
        1. 视频有任何目标阶段处于 running 状态
        2. 视频 metadata 中标记为 unavailable
        3. 视频所有目标阶段都已 completed（除非 force=True）
        4. 视频有 failed task 且已超过最大重试次数
        """
        self._process_job_reconciler()
        processable = []
        recover = getattr(self.db, "recover_stale_running_tasks", None)
        if recover is not None:
            try:
                recovered = recover()
                if recovered:
                    logger.warning("Watch 自动回收 %d 个失联 running task", recovered)
            except Exception as exc:
                if "no such column" not in str(exc).lower():
                    logger.warning("回收 stale running task 失败: %s", exc)
        restricted_count = 0
        upcoming_count = 0
        target_steps = self._target_steps()
        
        for vid in video_ids:
            if self._has_active_web_job(vid):
                continue
            video = self.db.get_video(vid)
            if not video:
                continue
            
            # 排除 unavailable 视频
            meta = video.metadata or {}
            if meta.get('unavailable', False):
                continue
            if self._is_restricted_video(video):
                restricted_count += 1
                continue
            
            # A scheduled stream can be months away. Keep it discoverable, but
            # do not let its blocking downloader occupy the serial job queue.
            # Playlist sync refreshes its status; live streams remain eligible
            # for the existing real-time download path.
            if meta.get('live_status') == 'is_upcoming':
                self._pending_submission_ids.add(vid)
                upcoming_count += 1
                continue
            
            # 检查任务状态
            has_running = False
            has_failed = False
            all_completed = True
            
            for step in target_steps:
                task = self._get_latest_task(vid, step)
                if task and task['status'] == TaskStatus.RUNNING.value:
                    has_running = True
                    break
                if task and task['status'] == TaskStatus.FAILED.value:
                    has_failed = True
                if not task or not is_task_status_satisfied(task['status']):
                    all_completed = False
            
            if has_running:
                continue
            
            if all_completed and not self.force:
                continue
            
            # 排除超过重试上限的失败视频
            if has_failed and self._retries_exhausted(vid):
                self._record_exhausted_candidate(vid)
                continue
            
            processable.append(vid)
        
        if restricted_count:
            logger.info(f"Watch 忽略 {restricted_count} 个明确受限的成员限定/私有视频")
        if upcoming_count:
            logger.info("Watch 暂缓 %d 个未开播预约，后续轮次刷新状态，不占用处理队列", upcoming_count)
        return processable

    def _has_active_web_job(self, video_id: str) -> bool:
        """Avoid duplicate Watch submissions while a queued/running job owns vid.

        Older/minimal test databases may not have ``web_jobs``; in that case
        task-state filtering remains the authoritative fallback.
        """
        has_stale_job = False
        try:
            with self.db.get_connection() as conn:
                rows = conn.execute(
                    """SELECT * FROM web_jobs WHERE status IN ('pending', 'running')"""
                ).fetchall()
                for row in rows:
                    try:
                        ids = json.loads(row["video_ids"] or "[]")
                    except (TypeError, ValueError):
                        ids = []
                    if video_id not in ids:
                        continue
                    if row["status"] == "pending":
                        return True
                    pid = row["pid"]
                    owner = row["owner"] if "owner" in row.keys() else None
                    if pid and self._is_owner_alive(pid, owner):
                        return True
                    has_stale_job = True
                    # The process no longer owns this video, but task rows may
                    # already show a complete or partially complete job. Only
                    # JobManager may reconcile the WebJob status from those
                    # rows; marking it failed here races its final status poll.
        except Exception as exc:
            # A missing table on an older database must not block discovery.
            if "no such table" not in str(exc).lower():
                logger.warning(f"检查视频 {video_id} 的 web job 失败，将回退到 task 状态: {exc}")
        if has_stale_job:
            # A job can exit after the round's refresh. Finalize it before
            # allowing this video to create newer task records in a retry.
            self._process_job_reconciler()
        return False
    
    def _get_retry_candidates(self, video_ids: List[str]) -> List[str]:
        """
        从视频列表中找出之前失败且可以重试的视频
        
        目标阶段未完成的视频都可恢复，包括 fail-fast 批次中尚未启动、没有
        task 记录的尾项。只有实际存在 failed task 的视频才消耗重试次数。
        """
        self._process_job_reconciler()
        candidates = []
        recover = getattr(self.db, "recover_stale_running_tasks", None)
        if recover is not None:
            try:
                recover()
            except Exception as exc:
                if "no such column" not in str(exc).lower():
                    logger.warning("回收 stale running task 失败: %s", exc)
        target_steps = self._target_steps()
        
        for vid in video_ids:
            if self._has_active_web_job(vid):
                continue
            video = self.db.get_video(vid)
            if not video:
                continue
            
            meta = video.metadata or {}
            if meta.get('unavailable', False) or self._is_restricted_video(video):
                continue
            if meta.get('live_status') == 'is_upcoming':
                continue
            
            has_failed = False
            has_running = False
            all_completed = True
            
            for step in target_steps:
                task = self._get_latest_task(vid, step)
                if task:
                    if task['status'] == TaskStatus.RUNNING.value:
                        has_running = True
                        break
                    if task['status'] == TaskStatus.FAILED.value:
                        has_failed = True
                    if not is_task_status_satisfied(task['status']):
                        all_completed = False
                else:
                    all_completed = False
            
            if has_running or all_completed:
                continue

            if has_failed and self._retries_exhausted(vid):
                self._record_exhausted_candidate(vid)
                continue
            candidates.append(vid)
        
        return candidates

    @staticmethod
    def _is_restricted_video(video) -> bool:
        """Whether a playlist entry is explicitly marked membership-only/private."""
        metadata = video.metadata or {}
        return is_restricted_youtube_entry(metadata.get("availability"), video.title or "")

    def _has_failed_requested_step(self, video_id: str) -> bool:
        for step in self._target_steps():
            task = self._get_latest_task(video_id, step)
            if task and task["status"] == TaskStatus.FAILED.value:
                return True
        return False
    
    def _get_latest_task(self, video_id: str, step: TaskStep):
        """获取视频某个阶段的最新 task 记录"""
        with self.db.get_connection() as conn:
            row = conn.execute(
                "SELECT status, error_message FROM tasks WHERE video_id = ? AND step = ? ORDER BY id DESC LIMIT 1",
                (video_id, step.value)
            ).fetchone()
            return row

    def _retries_exhausted(self, video_id: str) -> bool:
        """失败次数是否已到上限。断网或对方服务故障时多给机会，恢复后自动接着处理。"""
        errors = [task['error_message'] or '' for step in self._target_steps()
                  if (task := self._get_latest_task(video_id, step)) and task['status'] == TaskStatus.FAILED.value]
        temporary = bool(errors) and all(_TEMPORARY_FAILURE.search(error) for error in errors)
        limit = self._max_retries * (_TEMPORARY_RETRY_FACTOR if temporary else 1)
        return self._retry_counts.get(video_id, 0) >= limit

    def _record_exhausted_candidate(self, video_id: str) -> None:
        for step in self._target_steps():
            task = self._get_latest_task(video_id, step)
            if task and task['status'] == TaskStatus.FAILED.value:
                reason = (task['error_message'] or '未记录失败原因').replace('\n', ' ')[:300]
                self._round_blocked[video_id] = (
                    f'{video_id} [{step.value}] 自动重试已用尽，等待修复后恢复: {reason}'
                )
                return
    
    # ========== 任务提交 ==========
    
    def _submit_process_job(self, video_ids: List[str], playlist_id: str) -> Optional[str]:
        """
        通过注入的 submitter 提交 process job 处理视频。
        
        Returns:
            job_id 字符串（用于追踪），失败返回 None
        """
        if not video_ids:
            return None
        
        # stages 字符串转列表（JobManager 接口需要 List[str]）
        steps = self.stages.split(",") if self.stages else ["all"]
        
        try:
            job_id = self._process_job_submitter(
                video_ids=video_ids,
                steps=steps,
                gpu_device=self.gpu_device,
                force=self.force,
                concurrency=self.concurrency,
                playlist_id=playlist_id,
                fail_fast=self.fail_fast,
            )
            logger.info(
                f"通过 process submitter 提交处理任务: {job_id}, "
                f"{len(video_ids)} 个视频, stages={self.stages}, playlist={playlist_id}"
            )
            return job_id
            
        except Exception as e:
            logger.error(f"提交任务失败: {e}")
            return None
    
    # ========== Session 管理 ==========
    
    def _check_existing_sessions(self):
        """检查是否已有同 playlist 的 running session"""
        with self.db.get_connection() as conn:
            rows = conn.execute(
                "SELECT session_id, playlist_ids, pid, config FROM watch_sessions WHERE status = 'running'"
            ).fetchall()
        
        for row in rows:
            try:
                existing_playlists = json.loads(row['playlist_ids'] or '[]')
            except (TypeError, ValueError, json.JSONDecodeError):
                logger.warning(
                    f"Watch session {row['session_id']} 的 playlist_ids 无法解析，"
                    "按失效 session 处理。"
                )
                existing_playlists = []
            overlap = set(existing_playlists) & set(self.playlist_ids)
            
            if overlap:
                existing_pid = row['pid']
                session_id = row['session_id']
                
                # PID alone is not an ownership proof: Linux may reuse it.
                expected_identity = self._recorded_identity(row)
                if existing_pid and self._is_owner_alive(existing_pid, expected_identity):
                    identity_matches = self._identity_matches(existing_pid, expected_identity)
                    if not identity_matches:
                        logger.info(
                            "清理 PID 已复用的 Watch session %s (pid=%s)",
                            session_id, existing_pid,
                        )
                        self._mark_session_stopped(session_id, error="PID 已复用，owner identity 不匹配")
                        continue
                    if self.force:
                        logger.warning(
                            f"强制覆盖: 停止已有 session {session_id} "
                            f"(pid={existing_pid}, playlists={overlap})"
                        )
                        self._stop_existing_session(session_id, existing_pid, expected_identity)
                    else:
                        raise RuntimeError(
                            f"Playlist {overlap} 已被 session {session_id} "
                            f"(pid={existing_pid}) 监控中。"
                            f"使用 --force 强制覆盖，或先停止已有 session。"
                        )
                else:
                    # PID 已死，标记为 stopped
                    logger.info(
                        f"清理死亡 session {session_id} (pid={existing_pid})"
                    )
                    self._mark_session_stopped(session_id, error="进程已不存在")
    
    def _restore_previous_session_candidates(self) -> None:
        """Recover unfinished candidates recorded by earlier Watch sessions.

        Empty rounds must not erase earlier candidate ownership. Read every
        candidate-bearing round from sessions using the current discovery
        policy, then discard candidates whose requested stages are complete
        or whose videos are unavailable/restricted. Active jobs and upcoming
        streams remain owned candidates; normal round filtering defers them.
        Only a recorded submission that was also a retry consumes retry budget.
        """
        sessions_by_playlist: Dict[str, List[str]] = {playlist_id: [] for playlist_id in self.playlist_ids}
        submitted_ids: Set[str] = set()
        pending_ids: Set[str] = set()
        retry_counts: Dict[str, int] = {}
        with self.db.get_connection() as conn:
            rows = conn.execute(
                """SELECT session_id, playlist_ids, config FROM watch_sessions
                   WHERE status != 'running' ORDER BY started_at DESC"""
            ).fetchall()
            for row in rows:
                try:
                    session_config = json.loads(row["config"] or "{}")
                    session_playlists = json.loads(row["playlist_ids"] or "[]")
                except (TypeError, ValueError):
                    continue
                if session_config.get("watch_candidate_policy") != "newer-than-known":
                    continue
                for playlist_id in set(session_playlists) & set(self.playlist_ids):
                    sessions_by_playlist[playlist_id].append(row["session_id"])

            for playlist_id, session_ids in sessions_by_playlist.items():
                for session_id in session_ids:
                    rounds = conn.execute(
                        """SELECT submitted_video_ids, retry_video_ids FROM watch_rounds
                           WHERE session_id = ? AND playlist_id = ?
                             AND (submitted_video_ids IS NOT NULL
                                  OR retry_video_ids IS NOT NULL)""",
                        (session_id, playlist_id),
                    ).fetchall()
                    for row in rounds:
                        try:
                            submitted = set(json.loads(row["submitted_video_ids"] or "[]"))
                            retries = set(json.loads(row["retry_video_ids"] or "[]"))
                        except (TypeError, ValueError):
                            continue
                        submitted_ids.update(submitted)
                        pending_ids.update(retries - submitted)
                        for video_id in retries & submitted:
                            retry_counts[video_id] = retry_counts.get(video_id, 0) + 1

        target_steps = self._target_steps()
        for video_id in submitted_ids | pending_ids:
            video = self.db.get_video(video_id)
            if not video or (video.metadata or {}).get("unavailable") or self._is_restricted_video(video):
                continue
            all_completed = True
            for step in target_steps:
                task = self._get_latest_task(video_id, step)
                if not task or not is_task_status_satisfied(task["status"]):
                    all_completed = False
                    break
            if all_completed:
                continue
            if video_id in submitted_ids:
                self._session_submitted_ids.add(video_id)
            else:
                self._pending_submission_ids.add(video_id)
            if video_id in retry_counts:
                self._retry_counts[video_id] = retry_counts[video_id]

        recovered_count = len(self._session_submitted_ids | self._pending_submission_ids)
        if recovered_count:
            logger.info(
                f"从先前 Watch session 恢复 {recovered_count} 个未完成候选"
            )

    def _stop_existing_session(self, session_id: str, pid: int, identity: Optional[str] = None):
        """停止已有的 session，它可能运行在另一台机器上"""
        self.request_stop(self.db, pid, identity)
        # 等待一小段时间让进程退出
        time.sleep(2)
        self._mark_session_stopped(session_id, error="被新 session 强制替换")
    
    def _create_session(self):
        """在数据库中创建 watch session 记录"""
        now = datetime.now()
        config_json = json.dumps({
            'interval': self.interval_minutes,
            'stages': self.stages,
            'gpu': self.gpu_device,
            'concurrency': self.concurrency,
            'force': self.force,
            'fail_fast': self.fail_fast,
            'once': self.once,
            'watch_candidate_policy': 'newer-than-known',
            'pid_identity': db_engine.owner_marker(self.db.db_path, self._pid),
        }, ensure_ascii=False)
        
        # The preflight check in run() is useful for a clear error, but it is
        # not an ownership boundary: two Watch processes can pass it at the
        # same time. Serialize the overlap check and INSERT in one SQLite
        # transaction so only one process can claim a playlist set.
        replaced = []
        with self.db.get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT session_id, playlist_ids, pid, config FROM watch_sessions WHERE status = 'running'"
            ).fetchall()
            for row in rows:
                try:
                    existing_playlists = json.loads(row["playlist_ids"] or "[]")
                except (TypeError, ValueError):
                    existing_playlists = []
                overlap = set(existing_playlists) & set(self.playlist_ids)
                if not overlap:
                    continue

                existing_pid = row["pid"]
                expected_identity = self._recorded_identity(row)
                if existing_pid and self._is_owner_alive(existing_pid, expected_identity):
                    if not self._identity_matches(existing_pid, expected_identity):
                        conn.execute(
                            """UPDATE watch_sessions SET status = 'stopped',
                               stopped_at = ?, error = ? WHERE session_id = ?""",
                            (now.isoformat(), "PID 已复用，owner identity 不匹配", row["session_id"]),
                        )
                        continue
                    if not self.force:
                        raise RuntimeError(
                            f"Playlist {overlap} 已被 session {row['session_id']} "
                            f"(pid={existing_pid}) 监控中。"
                            "使用 --force 强制覆盖，或先停止已有 session。"
                        )
                    replaced.append((existing_pid, expected_identity))
                    conn.execute(
                        """UPDATE watch_sessions SET status = 'stopped',
                           stopped_at = ?, error = ? WHERE session_id = ?""",
                        (now.isoformat(), "被新 session 强制替换", row["session_id"]),
                    )
                else:
                    conn.execute(
                        """UPDATE watch_sessions SET status = 'stopped',
                           stopped_at = ?, error = ? WHERE session_id = ?""",
                        (now.isoformat(), "进程已不存在", row["session_id"]),
                    )

            conn.execute("""
                INSERT INTO watch_sessions 
                (session_id, playlist_ids, status, pid, config, started_at, next_check_at)
                VALUES (?, ?, 'running', ?, ?, ?, ?)
            """, (
                self._session_id,
                json.dumps(self.playlist_ids),
                self._pid,
                config_json,
                now.isoformat(),
                now.isoformat(),
            ))
        for pid, identity in replaced:  # 停止请求也要写数据库，放在上面的事务里会自己等自己
            self.request_stop(self.db, pid, identity)
    
    def _update_session_stats(self, new_found: int, jobs_submitted: int):
        """更新 session 的累计统计"""
        now = datetime.now()
        with self.db.get_connection() as conn:
            conn.execute("""
                UPDATE watch_sessions SET
                    total_rounds = total_rounds + 1,
                    total_new_found = total_new_found + ?,
                    total_jobs_submitted = total_jobs_submitted + ?,
                    last_check_at = ?
                WHERE session_id = ?
            """, (new_found, jobs_submitted, now.isoformat(), self._session_id))
    
    def _update_session_next_check(self, next_check: datetime):
        """更新下次检查时间"""
        with self.db.get_connection() as conn:
            conn.execute(
                "UPDATE watch_sessions SET next_check_at = ? WHERE session_id = ?",
                (next_check.isoformat(), self._session_id)
            )
    
    def _update_session_error(self, error: str):
        """更新 session 错误状态"""
        with self.db.get_connection() as conn:
            conn.execute(
                "UPDATE watch_sessions SET status = 'error', error = ? WHERE session_id = ?",
                (error, self._session_id)
            )
    
    def _finalize_session(self):
        """Watch 退出时更新 session 状态"""
        if not self._session_id:
            return
        with self.db.get_connection() as conn:
            conn.execute("""
                UPDATE watch_sessions SET 
                    status = CASE WHEN status = 'error' THEN status ELSE 'stopped' END,
                    stopped_at = ?
                WHERE session_id = ?
            """, (datetime.now().isoformat(), self._session_id))
        logger.info(f"Watch session {self._session_id} 已结束")
    
    def _mark_session_stopped(self, session_id: str, error: Optional[str] = None):
        """将指定 session 标记为 stopped"""
        with self.db.get_connection() as conn:
            conn.execute("""
                UPDATE watch_sessions SET status = 'stopped', stopped_at = ?, error = ?
                WHERE session_id = ?
            """, (datetime.now().isoformat(), error, session_id))
    
    # ========== Round 记录 ==========
    
    def _record_round(
        self,
        playlist_id: str,
        started_at: datetime,
        new_videos_found: int = 0,
        jobs_submitted: int = 0,
        submitted_video_ids: Optional[List[str]] = None,
        submitted_job_ids: Optional[List[str]] = None,
        retry_video_ids: Optional[List[str]] = None,
        error: Optional[str] = None,
    ):
        """记录一轮检查的结果"""
        with self.db.get_connection() as conn:
            conn.execute("""
                INSERT INTO watch_rounds
                (session_id, round_number, playlist_id, started_at, finished_at,
                 new_videos_found, jobs_submitted, submitted_video_ids, submitted_job_ids,
                 retry_video_ids, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                self._session_id,
                self._round_number,
                playlist_id,
                started_at.isoformat(),
                datetime.now().isoformat(),
                new_videos_found,
                jobs_submitted,
                json.dumps(submitted_video_ids) if submitted_video_ids else None,
                json.dumps(submitted_job_ids) if submitted_job_ids else None,
                json.dumps(retry_video_ids) if retry_video_ids else None,
                error,
            ))
    
    def _record_round_error(self, playlist_id: str, error: str):
        """记录本轮错误"""
        self._record_round(
            playlist_id=playlist_id,
            started_at=datetime.now(),
            error=error,
        )
    
    # ========== 工具方法 ==========
    
    @staticmethod
    def _is_pid_alive(pid: int) -> bool:
        """检查本机进程是否存活"""
        return process.is_alive(pid)

    def _is_owner_alive(self, pid: int, identity: Optional[str]) -> bool:
        """检查进程是否存活，它可能运行在另一台机器上"""
        if db_engine.owned_elsewhere(identity):
            return db_engine.remote_owner_alive(self.db.db_path, identity, pid)
        return self._is_pid_alive(pid)

    @staticmethod
    def _recorded_identity(row) -> Optional[str]:
        """watch_sessions 记录中的进程标识"""
        try:
            return json.loads(row["config"] or "{}").get("pid_identity")
        except (TypeError, ValueError, AttributeError):
            return None

    @staticmethod
    def _identity_matches(pid: int, identity: Optional[str]) -> bool:
        """进程号没有被别的程序重复使用；其他机器上的进程由心跳保证"""
        if not identity or db_engine.owned_elsewhere(identity):
            return True
        return identity.rpartition("|")[2] == _process_identity(pid)

    @staticmethod
    def request_stop(db, pid: int, identity: Optional[str]) -> None:
        """请求 Watch 进程停止"""
        if db_engine.owned_elsewhere(identity):
            db_engine.stop_remote_owner(db.db_path, identity, pid)
            return
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
