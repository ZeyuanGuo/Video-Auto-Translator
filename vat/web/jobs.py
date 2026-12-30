"""
Web 任务持久化

任务通过子进程执行 CLI 命令，与 Web UI 完全解耦
"""
import os
import json
import subprocess
import sys
from typing import Optional, List, Dict
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from contextlib import contextmanager

from vat import db_engine
from vat.utils import process as processes
from vat.utils.logger import setup_logger
from vat.models import DEFAULT_STAGE_SEQUENCE, expand_stage_group
from vat.models import is_task_status_satisfied
from vat.database import Database, _process_identity
from vat.storage import Storage

logger = setup_logger("web.jobs")
RESULT_JSON_MARKER = "[RESULT_JSON]"


class JobStatus(Enum):
    """任务状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL_COMPLETED = "partial_completed"  # 部分视频失败，其余成功
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobConflictError(RuntimeError):
    """提交的视频已由活动 Job 保留，调用者可以稍后重试。"""

    def __init__(self, video_ids: List[str]):
        self.video_ids = video_ids
        super().__init__(f"以下视频已有待启动或运行中的任务: {', '.join(video_ids)}")


# 支持的 tools 任务类型（非 process 类型）
TOOLS_TASK_TYPES = {
    'fix-violation',
    'sync-playlist',
    'refresh-playlist',
    'retranslate-playlist',
    'upload-sync',
    'update-info',
    'replace-videos',
    'sync-db',
    'season-sync',
    'watch',
    'test-center',
}


@dataclass
class WebJob:
    """Web 任务记录"""
    job_id: str
    video_ids: List[str]
    steps: List[str]
    gpu_device: str
    force: bool
    status: JobStatus
    pid: Optional[int]
    log_file: Optional[str]
    progress: float
    error: Optional[str]
    created_at: datetime
    started_at: Optional[datetime]
    finished_at: Optional[datetime]
    upload_cron: Optional[str] = None
    concurrency: int = 1
    fail_fast: bool = False
    task_type: str = 'process'       # 'process' | tools 任务类型
    task_params: Optional[Dict] = None  # tools 任务的额外参数
    cancel_requested: bool = False
    owner: Optional[str] = None  # 任务所在机器，只在几台机器共用数据库时记录
    
    @property
    def is_tools_task(self) -> bool:
        """是否为 tools 类型任务（非视频处理 pipeline）"""
        return self.task_type != 'process'
    
    def to_dict(self) -> Dict:
        d = {
            "job_id": self.job_id,
            "task_id": self.job_id,  # 兼容模板使用 task_id
            "video_ids": self.video_ids,
            "steps": self.steps,
            "gpu_device": self.gpu_device,
            "force": self.force,
            "status": self.status.value,
            "pid": self.pid,
            "log_file": self.log_file,
            "progress": self.progress,
            "error": self.error,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "upload_cron": self.upload_cron,
            "concurrency": self.concurrency,
            "fail_fast": self.fail_fast,
            "task_type": self.task_type,
            "task_params": self.task_params or {},
            "cancel_requested": self.cancel_requested,
        }
        return d


def job_log_dir(storage_config) -> Path:
    """任务日志目录。几台机器共用数据库时放在共用的存储上，每台机器都能查看。"""
    if db_engine.is_server(storage_config.database_path):
        return Storage.at(storage_config.output_dir).job_logs_dir
    return Path(storage_config.database_path).parent / "job_logs"


class JobManager:
    """
    任务管理器
    
    任务通过子进程执行，与 Web 服务器生命周期解耦
    """
    PENDING_LAUNCH_TIMEOUT_SECONDS = 300
    
    def __init__(self, db_path: str, log_dir: str, config_path: Optional[str] = None):
        self.db_path = db_path
        self.log_dir = Path(log_dir)
        self.config_path = config_path
        self._logs_are_shared = self.log_dir == Storage(str(self.log_dir.parent)).job_logs_dir
        self.create_tables(db_path)

    def _prepare_log_dir(self) -> None:
        """日志放在共用的存储上时，先确认存储已连接，不在空的挂载点里建目录。"""
        if self._logs_are_shared:
            Database(self.db_path, output_base_dir=str(self.log_dir.parent)).require_storage()
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def _log_here(self, recorded: Optional[str]) -> Optional[str]:
        """数据库里记的日志路径，换算成在这台机器上的路径：各机器的挂载位置可以不同。"""
        if recorded and self._logs_are_shared and Path(recorded).parent.name == self.log_dir.name:
            return str(self.log_dir / Path(recorded).name)
        return recorded

    @staticmethod
    def _canonicalize_process_steps(steps: Optional[List[str]]) -> List[str]:
        """Persist concrete task step names so result aggregation matches tasks."""
        if not steps or any(str(step).lower() == "all" for step in steps):
            return [step.value for step in DEFAULT_STAGE_SEQUENCE]
        expanded = []
        for raw_step in steps:
            for step in expand_stage_group(str(raw_step).strip()):
                if step.value not in expanded:
                    expanded.append(step.value)
        order = {step.value: idx for idx, step in enumerate(DEFAULT_STAGE_SEQUENCE)}
        return sorted(expanded, key=order.__getitem__)
    
    def _get_connection(self):
        """获取数据库连接（上下文管理器，确保连接关闭）"""
        return self._open(self.db_path)

    @staticmethod
    @contextmanager
    def _open(db_path: str):
        conn = db_engine.connect(db_path)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    
    @classmethod
    def create_tables(cls, db_path: str) -> None:
        """初始化 web_jobs 表"""
        with cls._open(db_path) as conn:
            cursor = conn.cursor()
            db_engine.prepare_database(conn)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS web_jobs (
                    job_id TEXT PRIMARY KEY,
                    video_ids TEXT NOT NULL,
                    steps TEXT NOT NULL,
                    gpu_device TEXT DEFAULT 'auto',
                    force INTEGER DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending',
                    pid INTEGER,
                    log_file TEXT,
                    progress REAL DEFAULT 0.0,
                    error TEXT,
                    created_at TIMESTAMP NOT NULL,
                    started_at TIMESTAMP,
                    finished_at TIMESTAMP
                )
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_job_status ON web_jobs(status)")
            # 增量迁移：添加新列（已有则忽略）
            existing = {column["name"] for column in db_engine.table_columns(conn, "web_jobs")}
            for name, definition in {
                "upload_cron": "TEXT",
                "concurrency": "INTEGER DEFAULT 1",
                "fail_fast": "INTEGER DEFAULT 0",
                "task_type": "TEXT DEFAULT 'process'",
                "task_params": "TEXT DEFAULT '{}'",
                "cancel_requested": "INTEGER DEFAULT 0",
                # 几台机器共用数据库时，记录任务运行在哪台机器上
                "owner": "TEXT",
            }.items():
                if name in existing:
                    continue
                try:
                    cursor.execute(f"ALTER TABLE web_jobs ADD COLUMN {name} {definition}")
                except db_engine.OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():  # 另一个进程刚刚加过
                        raise
    
    def submit_job(
        self,
        video_ids: List[str],
        steps: List[str],
        gpu_device: str = "auto",
        force: bool = False,
        concurrency: int = 1,
        playlist_id: Optional[str] = None,
        upload_cron: Optional[str] = None,
        upload_batch_size: int = 1,
        upload_mode: str = 'cron',
        fail_fast: bool = False,
        delay_start: int = 0,
        task_type: str = 'process',
        task_params: Optional[Dict] = None
    ) -> str:
        """
        提交任务并立即启动子进程执行
        
        所有 task-specific 参数统一存储在 task_params JSON 字段中。
        对 process 类型，playlist_id / upload_batch_size / upload_mode
        会自动合并到 task_params；对 tools 类型，调用者直接传 task_params。
        
        Args:
            video_ids: 视频ID列表（process 类型必填；tools 类型可为空列表）
            steps: 处理步骤列表（process 类型为步骤名；tools 类型为 [task_type]）
            task_type: 任务类型，'process' 或 TOOLS_TASK_TYPES 中的值
            task_params: 任务特有参数（JSON 可序列化的 dict），会被持久化
            playlist_id, upload_batch_size, upload_mode: process 类型的便捷参数，
                内部自动合并到 task_params
        
        Returns:
            job_id
        """
        import uuid
        job_id = str(uuid.uuid4())[:8]
        now = datetime.now()
        log_file = str(self.log_dir / f"job_{job_id}.log")
        
        if task_type == 'process':
            video_ids = list(dict.fromkeys(video_ids))
            steps = self._canonicalize_process_steps(steps)
            self._refresh_stale_running_jobs()
            # 直接用命令行启动、已经崩溃的任务不属于任何 Job，不清理会一直挡住这个视频
            Database(self.db_path).recover_stale_running_tasks()

        # 统一：将 process 特有参数合并到 task_params
        merged_params = dict(task_params or {})
        if task_type == 'process':
            if playlist_id:
                merged_params['playlist_id'] = playlist_id
            if upload_batch_size != 1:
                merged_params['upload_batch_size'] = upload_batch_size
            if upload_mode and upload_mode != 'cron':
                merged_params['upload_mode'] = upload_mode
            if delay_start and delay_start > 0:
                merged_params['delay_start'] = delay_start
        
        # 写入数据库
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if task_type == 'process':
                # PENDING is a reservation before Popen. Serialize the
                # reservation check and INSERT across Web/Watch processes.
                conn.execute("BEGIN IMMEDIATE")
                rows = cursor.execute(
                    """SELECT video_ids, steps, status, force FROM web_jobs
                       WHERE task_type = 'process' AND status IN ('pending', 'running')"""
                ).fetchall()
                conflicts = set()
                task_table = "tasks" in db_engine.table_names(conn)
                for row in rows:
                    overlap = set(video_ids) & set(json.loads(row['video_ids']))
                    if (task_table and row['status'] == JobStatus.RUNNING.value
                            and not row['force']):
                        overlap.difference_update(self._get_completed_video_ids(
                            cursor, list(overlap), json.loads(row['steps'])
                        ))
                    conflicts.update(overlap)
                if video_ids and task_table:
                    placeholders = ','.join('?' for _ in video_ids)
                    active_tasks = cursor.execute(
                        f"""SELECT DISTINCT video_id FROM (
                                SELECT video_id, status,
                                       ROW_NUMBER() OVER (
                                           PARTITION BY video_id, step ORDER BY id DESC
                                       ) AS rn
                                FROM tasks WHERE video_id IN ({placeholders})
                            ) AS latest WHERE rn = 1 AND status = 'running'""",
                        video_ids,
                    ).fetchall()
                    conflicts.update(row['video_id'] for row in active_tasks)
                if conflicts:
                    raise JobConflictError([vid for vid in video_ids if vid in conflicts])
            cursor.execute("""
                INSERT INTO web_jobs 
                (job_id, video_ids, steps, gpu_device, force, status, log_file, created_at,
                 upload_cron, concurrency, fail_fast, task_type, task_params)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                job_id,
                json.dumps(video_ids),
                json.dumps(steps),
                gpu_device,
                1 if force else 0,
                JobStatus.PENDING.value,
                log_file,
                now,
                upload_cron,
                concurrency,
                1 if fail_fast else 0,
                task_type,
                json.dumps(merged_params),
            ))
        
        try:
            # 启动子进程
            self._start_job_process(
                job_id, video_ids, steps, gpu_device, force, log_file,
                concurrency, upload_cron, fail_fast, task_type, merged_params
            )
        except Exception:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM web_jobs WHERE job_id = ?", (job_id,))
            raise
        
        logger.info(f"任务已提交: {job_id}, type={task_type}, 步骤: {steps}")
        return job_id

    def submit_process_job(
        self,
        *,
        video_ids: List[str],
        steps: List[str],
        gpu_device: str = "auto",
        force: bool = False,
        concurrency: int = 1,
        playlist_id: Optional[str] = None,
        upload_cron: Optional[str] = None,
        upload_batch_size: int = 1,
        upload_mode: str = 'cron',
        fail_fast: bool = False,
        delay_start: int = 0,
    ) -> str:
        """通过显式 process 边界提交视频处理任务。"""
        return self.submit_job(
            video_ids=video_ids,
            steps=steps,
            gpu_device=gpu_device,
            force=force,
            concurrency=concurrency,
            playlist_id=playlist_id,
            upload_cron=upload_cron,
            upload_batch_size=upload_batch_size,
            upload_mode=upload_mode,
            fail_fast=fail_fast,
            delay_start=delay_start,
            task_type='process',
        )

    def submit_tools_job(
        self,
        *,
        task_type: str,
        task_params: Optional[Dict] = None,
        steps: Optional[List[str]] = None,
    ) -> str:
        """通过显式 tools 边界提交非 process 任务。"""
        if task_type not in TOOLS_TASK_TYPES:
            raise ValueError(f"Unknown tools task_type: {task_type}")
        return self.submit_job(
            video_ids=[],
            steps=steps or [task_type],
            task_type=task_type,
            task_params=task_params,
        )

    def _start_job_process(
        self,
        job_id: str,
        video_ids: List[str],
        steps: List[str],
        gpu_device: str,
        force: bool,
        log_file: str,
        concurrency: int = 1,
        upload_cron: Optional[str] = None,
        fail_fast: bool = False,
        task_type: str = 'process',
        task_params: Optional[Dict] = None
    ):
        """启动子进程执行任务
        
        task-specific 参数统一从 task_params 读取，不再散落在函数签名中。
        """
        params = task_params or {}
        if task_type != 'process':
            cmd = self._build_tools_command(task_type, params, self.config_path)
        else:
            cmd = self._build_process_command(
                video_ids, steps, gpu_device, force, concurrency,
                upload_cron, fail_fast, params, self.config_path
            )
        
        logger.info(f"启动命令: {' '.join(cmd)}")
        
        # 打开日志文件
        self._prepare_log_dir()
        log_fd = open(log_file, "w", buffering=1, encoding="utf-8")  # 行缓冲
        process = None
        try:
            # 启动子进程（PYTHONUNBUFFERED=1 确保日志实时写入文件，不被缓冲）
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONUTF8"] = "1"  # Windows 默认编码写不出部分中文和日文
            
            process = processes.spawn_background(
                cmd,
                stdout=log_fd,
                cwd=str(Path(__file__).parent.parent.parent),  # VAT 项目根目录
                env=env,
            )
            db_engine.report_child(self.db_path, process.pid)
            owner = db_engine.owner_marker(self.db_path, process.pid)
            
            # 更新数据库
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE web_jobs 
                    SET status = ?, pid = ?, owner = ?, started_at = ?
                    WHERE job_id = ?
                """, (JobStatus.RUNNING.value, process.pid, owner, datetime.now(), job_id))
        except Exception:
            if process is not None:
                self._terminate_process_group(process.pid)
            raise
        finally:
            log_fd.close()
        
        logger.info(f"任务进程已启动: {job_id}, PID: {process.pid}")

    def _terminate_process_group(self, pid: int) -> None:
        """终止任务进程组；用于启动失败后的兜底清理。"""
        if processes.terminate_tree(pid):
            logger.warning(f"任务启动未完成，已终止遗留子进程组: pid={pid}")
        else:
            logger.warning(f"任务启动清理时未找到进程: pid={pid}")
    
    @staticmethod
    def _build_process_command(
        video_ids: List[str],
        steps: List[str],
        gpu_device: str,
        force: bool,
        concurrency: int,
        upload_cron: Optional[str],
        fail_fast: bool,
        task_params: Dict,
        config_path: Optional[str] = None,
    ) -> List[str]:
        """构建 vat process 命令
        
        通用参数从函数签名传入，task-specific 参数从 task_params 读取：
        - playlist_id: playlist 上下文
        - upload_batch_size: 每次上传批次大小
        - upload_mode: 定时上传模式 (cron/dtime)
        """
        cmd = [sys.executable, "-m", "vat"]
        if config_path:
            cmd.extend(["-c", config_path])
        cmd.append("process")
        
        for vid in video_ids:
            cmd.extend(["-v", vid])
        
        if steps:
            cmd.extend(["-s", ",".join(steps)])
        
        if gpu_device != "auto":
            cmd.extend(["-g", gpu_device])
        
        if force:
            cmd.append("-f")
        
        # task-specific: playlist_id
        playlist_id = task_params.get('playlist_id')
        if playlist_id:
            cmd.extend(["-p", str(playlist_id)])
        
        if concurrency > 1:
            cmd.extend(["-c", str(concurrency)])
        
        if upload_cron:
            cmd.extend(["--upload-cron", upload_cron])
        
        # task-specific: upload_batch_size
        upload_batch_size = task_params.get('upload_batch_size', 1)
        if upload_batch_size and int(upload_batch_size) > 1:
            cmd.extend(["--upload-batch-size", str(upload_batch_size)])
        
        # task-specific: upload_mode
        upload_mode = task_params.get('upload_mode', 'cron')
        if upload_mode and upload_mode != 'cron':
            cmd.extend(["--upload-mode", str(upload_mode)])
        
        if fail_fast:
            cmd.append("--fail-fast")
        
        # task-specific: delay_start
        delay_start = task_params.get('delay_start', 0)
        if delay_start and int(delay_start) > 0:
            cmd.extend(["--delay-start", str(delay_start)])
        
        return cmd
    
    @staticmethod
    def _build_tools_command(
        task_type: str,
        params: Dict,
        config_path: Optional[str] = None,
    ) -> List[str]:
        """根据 task_type 和 params 构建 vat tools <subcommand> 命令

        每个 task_type 对应一个 vat tools 子命令，参数从 params dict 映射到 CLI 选项。
        """
        if task_type not in TOOLS_TASK_TYPES:
            raise ValueError(f"Unknown tools task_type: {task_type}")

        cmd = [sys.executable, "-m", "vat"]
        if config_path:
            cmd.extend(["-c", config_path])
        cmd.extend(["tools", task_type])

        # 通用映射：params 中的 key 转换为 CLI 选项
        # 布尔值 True → --flag，False → 不加
        # 其他值 → --key value
        PARAM_MAP = {
            'fix-violation': {
                'aid': '--aid',
                'video_path': '--video-path',
                'margin': '--margin',
                'mask_text': '--mask-text',
                'dry_run': '--dry-run',
                'max_rounds': '--max-rounds',
                'wait_seconds': '--wait-seconds',
            },
            'sync-playlist': {
                'playlist_id': '--playlist',
                'url': '--url',
                'fetch_upload_dates': '--fetch-dates',
            },
            'refresh-playlist': {
                'playlist_id': '--playlist',
                'force_refetch': '--force-refetch',
                'force_retranslate': '--force-retranslate',
            },
            'retranslate-playlist': {
                'playlist_id': '--playlist',
            },
            'upload-sync': {
                'playlist_id': '--playlist',
                'retry_delay': '--retry-delay',
            },
            'update-info': {
                'playlist_id': '--playlist',
                'dry_run': '--dry-run',
            },
            'replace-videos': {
                'job_id': '--job-id',
                'video_ids': '--video-id',
                'limit': '--limit',
                'dry_run': '--dry-run',
                'check_remote': '--check-remote',
                'skip_verified': '--skip-verified',
                'yes': '--yes',
                'sleep_seconds': '--sleep-seconds',
                'verify_metadata': '--verify-metadata',
            },
            'sync-db': {
                'season_id': '--season',
                'playlist_id': '--playlist',
                'dry_run': '--dry-run',
            },
            'season-sync': {
                'playlist_id': '--playlist',
            },
            'watch': {
                'playlist_ids': '--playlist',  # 特殊处理：多值参数
                'interval': '--interval',
                'once': '--once',
                'stages': '--stages',
                'gpu': '--gpu',
                'concurrency': '--concurrency',
                'force': '--force',
                'fail_fast': '--fail-fast',
            },
            'test-center': {
                'kind': '--kind',
                'target_id': '--target-id',
                'video_id': '--video-id',
                # Network custom probes arrive from the Web API as ``url``;
                # the CLI exposes the same value through its generic path
                # option. Keep both names supported for existing callers.
                'url': '--path',
                'path': '--path',
                'stage': '--stage',
            },
        }

        mapping = PARAM_MAP.get(task_type, {})
        for key, flag in mapping.items():
            value = params.get(key)
            if value is None:
                continue
            if isinstance(value, bool):
                if value:
                    cmd.append(flag)
            elif isinstance(value, list):
                # 多值参数：每个值分别传递（如 --playlist A --playlist B）
                for item in value:
                    cmd.extend([flag, str(item)])
            else:
                cmd.extend([flag, str(value)])

        return cmd
    
    def get_job(self, job_id: str) -> Optional[WebJob]:
        """获取任务信息"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM web_jobs WHERE job_id = ?", (job_id,))
            row = cursor.fetchone()
            
            if row:
                return self._row_to_job(row)
        return None
    
    def list_jobs(self, limit: int = 50) -> List[WebJob]:
        """列出任务"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM web_jobs 
                ORDER BY created_at DESC 
                LIMIT ?
            """, (limit,))
            
            return [self._row_to_job(row) for row in cursor.fetchall()]

    def find_latest_job(
        self,
        task_type: str,
        task_params_subset: Optional[Dict] = None,
        statuses: Optional[List[JobStatus]] = None,
        limit: Optional[int] = None,
    ) -> Optional[WebJob]:
        """
        按 task_type + task_params 子集查找最近的任务。

        用于 Web 路由按业务 scope（如 playlist_id）反查后台任务，
        逐步替代进程内状态字典。
        """
        expected_params = task_params_subset or {}
        with self._get_connection() as conn:
            cursor = conn.cursor()
            query = "SELECT * FROM web_jobs WHERE task_type = ?"
            params = [task_type]

            if statuses:
                placeholders = ",".join("?" for _ in statuses)
                query += f" AND status IN ({placeholders})"
                params.extend(status.value for status in statuses)

            query += " ORDER BY created_at DESC"
            if limit is not None:
                query += " LIMIT ?"
                params.append(limit)

            cursor.execute(query, params)
            for row in cursor.fetchall():
                job = self._row_to_job(row)
                actual_params = job.task_params or {}
                if all(actual_params.get(key) == value for key, value in expected_params.items()):
                    return job
        return None
    
    def cancel_job(self, job_id: str) -> bool:
        """发起取消请求，不在调用线程中阻塞等待子进程退出。"""
        self.update_job_status(job_id)
        job = self.get_job(job_id)
        if not job or job.status != JobStatus.RUNNING or not job.pid:
            return False

        if db_engine.owned_elsewhere(job.owner):
            stopping = db_engine.stop_remote_owner(self.db_path, job.owner, job.pid)
        else:
            stopping = processes.terminate_tree(job.pid)
        if not stopping:
            # 进程已在退出/已退出，刷新状态后再决定能否视作取消完成。
            self.update_job_status(job_id)
            return False

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE web_jobs
                SET cancel_requested = 1
                WHERE job_id = ?
            """, (job_id,))

        logger.info(f"已发送取消请求: {job_id}, PID: {job.pid}")
        return True

    def _mark_job_cancelled(self, job_id: str, pid: int) -> bool:
        """将任务标记为已取消。"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE web_jobs 
                SET status = ?, finished_at = ?
                WHERE job_id = ?
            """, (JobStatus.CANCELLED.value, datetime.now(), job_id))
        
        logger.info(f"任务已取消: {job_id}, PID: {pid}")
        return True

    def _is_process_alive(self, pid: int) -> bool:
        """检查本机进程是否仍在运行；僵尸进程视为已结束。"""
        return processes.is_alive(pid)

    def _is_owner_alive(self, pid: int, owner: Optional[str]) -> bool:
        """检查任务进程是否仍在运行，任务可能在另一台机器上。"""
        if db_engine.owned_elsewhere(owner):
            return db_engine.remote_owner_alive(self.db_path, owner, pid)
        # 进程号可能已被系统分给别的程序；旧记录没有启动标记，只能按进程号判断
        same_process = not owner or _process_identity(pid) == owner.rpartition("|")[2]
        return same_process and self._is_process_alive(pid)
    
    def _parse_progress_from_log(self, log_file: str) -> float:
        """从日志中解析实时进度
        
        优先解析批次总进度 [TOTAL:N%]，回退到单视频进度 [N%]。
        批次总进度考虑了多视频处理场景，不会在每个视频间反复 0→100%。
        """
        if not log_file or not Path(log_file).exists():
            return 0.0
        
        try:
            log_content = Path(log_file).read_text(encoding="utf-8", errors="replace")
            lines = log_content.strip().split("\n")
            
            import re
            for line in reversed(lines):
                # 优先匹配批次总进度：[TOTAL:50%]
                total_match = re.search(r'\[TOTAL:(\d+)%\]', line)
                if total_match:
                    return float(total_match.group(1)) / 100.0
                # 回退：匹配单视频进度 [50%]
                match = re.search(r'\[(\d+)%\]', line)
                if match:
                    return float(match.group(1)) / 100.0
        except Exception:
            pass
        
        return 0.0
    
    def update_job_status(self, job_id: str):
        """检查并更新任务状态（通过检查进程是否存在）"""
        job = self.get_job(job_id)
        if not job or job.status != JobStatus.RUNNING:
            return

        if not job.pid:
            if not job.is_tools_task:
                self._cleanup_orphaned_running_tasks(job)
            with self._get_connection() as conn:
                conn.execute(
                    """UPDATE web_jobs
                       SET status = ?, error = ?, finished_at = ?
                       WHERE job_id = ? AND status = ?""",
                    (
                        JobStatus.FAILED.value,
                        "任务记录缺少有效 PID，已按孤儿任务清理",
                        datetime.now(),
                        job_id,
                        JobStatus.RUNNING.value,
                    ),
                )
            return

        if self._is_owner_alive(job.pid, job.owner):
            # 进程仍在运行，更新实时进度
            progress = self._parse_progress_from_log(job.log_file)
            if progress > job.progress:
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute("""
                        UPDATE web_jobs SET progress = ? WHERE job_id = ? AND status = ?
                    """, (progress, job_id, JobStatus.RUNNING.value))
            return
        
        if job.is_tools_task and self._logs_are_shared and not self.log_dir.is_dir():
            return  # 结果写在日志里，存储恢复连接后再判断

        # tools 任务没有 tasks 表记录，无需清理孤儿 task
        if not job.is_tools_task:
            self._cleanup_orphaned_running_tasks(job)

        if job.cancel_requested:
            status, error, progress = JobStatus.CANCELLED, None, self._parse_progress_from_log(job.log_file)
        else:
            # 判定 job 结果
            status, error, progress = self._determine_job_result(job)
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE web_jobs 
                SET status = ?, error = ?, progress = ?, finished_at = ?
                WHERE job_id = ? AND status = ?
            """, (status.value, error, progress, datetime.now(), job_id, JobStatus.RUNNING.value))
    
    def _cleanup_orphaned_running_tasks(self, job: WebJob):
        """清理 job 关联视频中残留的 running 状态 task
        
        仅清理实际 owner 已结束的最新 running task。视频和步骤可能已经
        被新 Job 或直接 CLI 接管，不能从旧 Job 已结束推导 task 已失联。
        """
        video_ids = job.video_ids
        requested_steps = job.steps
        if not video_ids or not requested_steps:
            return
        
        try:
            with self._get_connection() as conn:
                # Serialize selection and update so a concurrent task restart
                # cannot acquire ownership between the check and the write.
                conn.execute("BEGIN IMMEDIATE")
                cursor = conn.cursor()
                for vid in video_ids:
                    placeholders = ','.join('?' * len(requested_steps))
                    # 查找该视频在请求步骤中仍为 running 的最新 task 记录
                    cursor.execute(f"""
                        SELECT id, step, owner_pid, owner_started_at FROM (
                            SELECT id, step, status, owner_pid, owner_started_at,
                                   ROW_NUMBER() OVER (PARTITION BY step ORDER BY id DESC) as rn
                            FROM tasks
                            WHERE video_id = ? AND step IN ({placeholders})
                        ) AS latest WHERE rn = 1 AND status = 'running'
                    """, [vid] + requested_steps)
                    
                    orphaned = cursor.fetchall()
                    for row in orphaned:
                        owner_pid = row["owner_pid"]
                        # Legacy/direct-CLI rows may not carry ownership
                        # metadata. They are not provably owned by this
                        # WebJob, so leave them for Database's owner-aware
                        # stale-task recovery instead of guessing.
                        if not owner_pid or not row["owner_started_at"]:
                            continue
                        marker = str(row["owner_started_at"])
                        if db_engine.owned_elsewhere(marker):
                            if db_engine.remote_owner_alive(self.db_path, marker, owner_pid):
                                continue
                        elif (_process_identity(owner_pid) == marker.rpartition("|")[2]
                                and self._is_process_alive(owner_pid)):
                            continue
                        cursor.execute("""
                            UPDATE tasks SET status = 'failed', completed_at = ?,
                                   error_message = '进程异常终止（task owner 已退出）',
                                   owner_pid = NULL, owner_started_at = NULL, heartbeat_at = NULL
                            WHERE id = ? AND status = 'running'
                        """, (datetime.now(), row['id']))
                        logger.warning(
                            f"清理孤儿 task: video={vid} step={row['step']} "
                            f"task_id={row['id']} (job={job.job_id})"
                        )
        except Exception as e:
            logger.error(f"清理孤儿 running tasks 失败: {e}")
    
    def _determine_job_result(self, job: WebJob) -> tuple:
        """判定 job 结果
        
        - process 类型：查询 tasks 表中每个视频的各步骤状态
        - tools 类型：检查日志中的 [SUCCESS] / [FAILED:msg] 标记
        
        Args:
            job: WebJob 对象
            
        Returns:
            (status: JobStatus, error: Optional[str], progress: float)
        """
        if job.is_tools_task:
            return self._determine_tools_job_result(job)
        
        video_ids = job.video_ids
        requested_steps = job.steps
        
        if not video_ids or not requested_steps:
            return JobStatus.COMPLETED, None, 1.0
        
        # 查询所有相关视频的任务状态
        # 对每个视频，检查请求步骤中是否存在 failed / missing / incomplete。
        failed_videos = []  # [(video_id, step, error_message)]
        completed_videos = []
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            for vid in video_ids:
                # 获取该视频各步骤的最新状态
                placeholders = ','.join('?' * len(requested_steps))
                cursor.execute(f"""
                    SELECT step, status, error_message,
                           ROW_NUMBER() OVER (PARTITION BY step ORDER BY id DESC) as rn
                    FROM tasks
                    WHERE video_id = ? AND step IN ({placeholders})
                """, [vid] + requested_steps)
                
                rows = cursor.fetchall()
                
                # 只取每个 step 的最新记录 (rn=1)
                step_statuses = {}
                for row in rows:
                    if row['rn'] == 1:
                        step_statuses[row['step']] = {
                            'status': row['status'],
                            'error': row['error_message']
                        }
                
                # 判断该视频的状态
                has_failed = False
                for step_name in requested_steps:
                    info = step_statuses.get(step_name, {})
                    if info.get('status') == 'failed':
                        has_failed = True
                        failed_videos.append((vid, step_name, info.get('error', '')))
                        break
                
                if has_failed:
                    continue

                incomplete_steps = []
                for step_name in requested_steps:
                    info = step_statuses.get(step_name, {})
                    if not is_task_status_satisfied(info.get('status')):
                        incomplete_steps.append(step_name)

                if incomplete_steps:
                    step_name = incomplete_steps[0]
                    failed_videos.append(
                        (vid, step_name, f"步骤未完成或缺少任务记录: {step_name}")
                    )
                else:
                    completed_videos.append(vid)
        
        total = len(video_ids)
        failed_count = len(failed_videos)
        completed_count = len(completed_videos)
        
        # 判定 job 状态
        if failed_count == 0:
            # 全部成功
            return JobStatus.COMPLETED, None, 1.0
        elif completed_count > 0:
            # 部分成功、部分失败
            progress = completed_count / total
            # 构建错误摘要
            error_parts = [f"{failed_count}/{total} 个视频处理失败:"]
            for vid, step, err in failed_videos[:5]:  # 最多显示 5 个
                short_err = err[:80] if err else '未知错误'
                error_parts.append(f"  {vid} [{step}]: {short_err}")
            if failed_count > 5:
                error_parts.append(f"  ... 还有 {failed_count - 5} 个失败")
            error_msg = "\n".join(error_parts)
            return JobStatus.PARTIAL_COMPLETED, error_msg, progress
        else:
            # 全部失败
            progress = self._parse_progress_from_log(job.log_file)
            error_parts = [f"全部 {total} 个视频处理失败:"]
            for vid, step, err in failed_videos[:5]:
                short_err = err[:80] if err else '未知错误'
                error_parts.append(f"  {vid} [{step}]: {short_err}")
            if failed_count > 5:
                error_parts.append(f"  ... 还有 {failed_count - 5} 个失败")
            error_msg = "\n".join(error_parts)
            return JobStatus.FAILED, error_msg, progress

    def _determine_tools_job_result(self, job: WebJob) -> tuple:
        """基于日志标记判定 tools 任务结果
        
        tools 子命令在完成时输出:
        - [SUCCESS] 成功完成
        - [SUCCESS] 成功信息... 成功并带消息
        - [FAILED] 失败原因... 失败并带原因
        """
        import re
        
        if not job.log_file or not Path(job.log_file).exists():
            return JobStatus.FAILED, "日志文件不存在", 0.0
        
        try:
            log_content = Path(job.log_file).read_text(encoding="utf-8", errors="replace")
            lines = log_content.strip().split("\n")
            
            # 从后往前搜索结果标记
            for line in reversed(lines):
                if '[SUCCESS]' in line:
                    # 提取 [SUCCESS] 后的消息
                    msg_match = re.search(r'\[SUCCESS\]\s*(.*)', line)
                    msg = msg_match.group(1).strip() if msg_match else ''
                    return JobStatus.COMPLETED, None, 1.0
                if '[FAILED]' in line:
                    msg_match = re.search(r'\[FAILED\]\s*(.*)', line)
                    error_msg = msg_match.group(1).strip() if msg_match else '未知错误'
                    progress = self._parse_progress_from_log(job.log_file)
                    return JobStatus.FAILED, error_msg, progress
            
            # 日志中没有明确标记，进程已结束但无标记——可能崩溃
            progress = self._parse_progress_from_log(job.log_file)
            # 检查最后几行是否有错误信息
            last_lines = lines[-5:] if len(lines) >= 5 else lines
            error_hint = '\n'.join(last_lines)[-200:]
            return JobStatus.FAILED, f"进程异常终止\n{error_hint}", progress
        except Exception as e:
            return JobStatus.FAILED, f"日志解析失败: {e}", 0.0
    
    def cleanup_all_orphaned_running_tasks(self):
        """收敛明确属于 WebJob 的孤儿 task。

        直接通过 CLI 启动的 process 没有 ``web_jobs`` 所有者，不能仅凭
        ``tasks.status=running`` 判定它已崩溃；这类任务必须保留，避免
        Web/Watch 启动清理误伤人类正在运行的 CLI。只有曾被 WebJob 声明
        拥有、且不再受活跃 WebJob 保护的任务才会被标记为 failed。
        """
        self._refresh_stale_running_jobs()

    def _refresh_stale_running_jobs(self) -> None:
        """在读取活动 job 视图前收敛死亡 running 与卡住 pending。"""
        with self._get_connection() as conn:
            now = db_engine.now(conn)
            rows = conn.execute(
                """SELECT job_id, pid, owner, status, created_at FROM web_jobs
                   WHERE status IN (?, ?)""",
                (JobStatus.RUNNING.value, JobStatus.PENDING.value),
            ).fetchall()

        for row in rows:
            if row["status"] == JobStatus.RUNNING.value:
                pid = row["pid"]
                if not pid or not self._is_owner_alive(pid, row["owner"]):
                    self.update_job_status(row["job_id"])
                continue

            created_raw = row["created_at"]
            try:
                created_at = datetime.fromisoformat(str(created_raw))
                pending_age = (now - created_at).total_seconds()
            except (TypeError, ValueError):
                pending_age = self.PENDING_LAUNCH_TIMEOUT_SECONDS + 1
            if pending_age >= self.PENDING_LAUNCH_TIMEOUT_SECONDS:
                with self._get_connection() as conn:
                    conn.execute(
                        """UPDATE web_jobs
                           SET status = ?, error = ?, finished_at = ?
                           WHERE job_id = ? AND status = ?""",
                        (
                            JobStatus.FAILED.value,
                            "任务一直处于 pending，未能启动子进程，已回收",
                            datetime.now(),
                            row["job_id"],
                            JobStatus.PENDING.value,
                        ),
                    )
                logger.warning("回收未启动的 pending job: %s", row["job_id"])
    
    def get_running_job_for_video(self, video_id: str) -> Optional[WebJob]:
        """查找正在处理指定视频且该视频尚未完成的 running job
        
        只有视频在 job 中尚未完成所有请求步骤时才算 active。
        已成功完成所有步骤的视频不再关联到 running job。
        """
        self._refresh_stale_running_jobs()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM web_jobs 
                WHERE status = 'running'
                ORDER BY created_at DESC
            """)
            for row in cursor.fetchall():
                job = self._row_to_job(row)
                if video_id in job.video_ids:
                    if job.force or not self._is_video_completed_in_job(cursor, video_id, job.steps):
                        return job
        return None
    
    def get_running_video_ids(self) -> set:
        """获取所有 running job 中尚未完成处理的 video_id 集合
        
        已在 job 中成功完成所有请求步骤的视频不再被阻塞，
        允许它们被提交到新任务中。
        """
        self._refresh_stale_running_jobs()
        result = set()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT video_ids, steps, force FROM web_jobs WHERE status = 'running'
            """)
            for row in cursor.fetchall():
                video_ids = json.loads(row['video_ids'])
                steps = json.loads(row['steps'])
                if not video_ids or not steps:
                    continue
                # Existing satisfied rows do not prove that a forced rerun
                # finished: the CLI may not have reached invalidation yet.
                completed_vids = set() if row['force'] else self._get_completed_video_ids(
                    cursor, video_ids, steps
                )
                for vid in video_ids:
                    if vid not in completed_vids:
                        result.add(vid)
        return result

    def get_running_and_queued_video_ids(self) -> set:
        """获取首页/列表页应隐藏的视频 ID 集合。

        包含两部分：
        1. 现有 running process job 中尚未完成处理的视频；
        2. running job 的 task_params 中显式声明的待处理视频列表。
        """
        result = set(self.get_running_video_ids())

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT task_params FROM web_jobs WHERE status = 'running'
            """)
            for row in cursor.fetchall():
                task_params = self._load_task_params(row['task_params'])
                result.update(self._extract_task_param_video_ids(task_params))

        return result

    @staticmethod
    def _load_task_params(task_params_raw) -> Dict:
        """安全解析 task_params JSON。"""
        if not task_params_raw:
            return {}

        if isinstance(task_params_raw, dict):
            return task_params_raw

        try:
            parsed = json.loads(task_params_raw)
        except Exception:
            return {}

        return parsed if isinstance(parsed, dict) else {}

    @classmethod
    def _extract_task_param_video_ids(cls, task_params: Optional[Dict]) -> set:
        """从 task_params 中提取待处理视频 ID 列表。"""
        if not isinstance(task_params, dict):
            return set()

        result = set()
        for key in (
            "todo_video_ids",
            "pending_video_ids",
            "queued_video_ids",
            "candidate_video_ids",
            "video_ids",
        ):
            result.update(cls._normalize_video_id_list(task_params.get(key)))

        todo_list = task_params.get("todo_list")
        if isinstance(todo_list, list):
            for item in todo_list:
                if isinstance(item, str) and item:
                    result.add(item)
                    continue
                if isinstance(item, dict):
                    video_id = item.get("video_id") or item.get("id")
                    if isinstance(video_id, str) and video_id:
                        result.add(video_id)

        return result

    @staticmethod
    def _normalize_video_id_list(raw_value) -> set:
        """将 JSON 字段中的视频 ID 列表标准化为 set[str]。"""
        if not isinstance(raw_value, list):
            return set()

        result = set()
        for item in raw_value:
            if isinstance(item, str) and item:
                result.add(item)
        return result
    
    @staticmethod
    def _is_video_completed_in_job(cursor, video_id: str, steps: List[str]) -> bool:
        """判断视频是否已在 job 中完成所有请求步骤
        
        Args:
            cursor: 已打开的 DB cursor（web_jobs 和 tasks 在同一库）
            video_id: 视频 ID
            steps: job 请求的步骤列表（如 ['download', 'whisper', ...]）
        
        Returns:
            True 表示该视频的所有请求步骤最新记录均为 satisfied（completed/skipped）
        """
        if not steps:
            return True
        placeholders = ','.join('?' * len(steps))
        cursor.execute(f"""
            SELECT COUNT(*) as completed_count FROM (
                SELECT step, status,
                       ROW_NUMBER() OVER (PARTITION BY step ORDER BY id DESC) as rn
                FROM tasks
                WHERE video_id = ? AND step IN ({placeholders})
            ) AS latest WHERE rn = 1 AND status IN ('completed', 'skipped')
        """, [video_id] + list(steps))
        row = cursor.fetchone()
        return row['completed_count'] >= len(steps)
    
    @staticmethod
    def _get_completed_video_ids(cursor, video_ids: List[str], steps: List[str]) -> set:
        """批量查询：哪些视频已完成 job 的所有请求步骤
        
        Args:
            cursor: 已打开的 DB cursor
            video_ids: 待检查的视频 ID 列表
            steps: job 请求的步骤列表
        
        Returns:
            已完成所有步骤的 video_id 集合
        """
        if not video_ids or not steps:
            return set()
        
        num_steps = len(steps)
        vid_ph = ','.join('?' * len(video_ids))
        step_ph = ','.join('?' * num_steps)
        
        cursor.execute(f"""
            SELECT video_id, COUNT(*) as completed_count FROM (
                SELECT video_id, step, status,
                       ROW_NUMBER() OVER (PARTITION BY video_id, step ORDER BY id DESC) as rn
                FROM tasks
                WHERE video_id IN ({vid_ph}) AND step IN ({step_ph})
            ) AS latest WHERE rn = 1 AND status IN ('completed', 'skipped')
            GROUP BY video_id
            HAVING COUNT(*) >= ?
        """, list(video_ids) + list(steps) + [num_steps])
        
        return {row['video_id'] for row in cursor.fetchall()}
    
    def get_log_content(self, job_id: str, tail_lines: int = 100) -> List[str]:
        """获取任务日志（最后 N 行）"""
        job = self.get_job(job_id)
        if not job or not job.log_file:
            return []
        
        log_path = Path(job.log_file)
        if not log_path.exists():
            return []
        
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
                return [line.rstrip() for line in lines[-tail_lines:]]
        except Exception as e:
            return [f"读取日志失败: {e}"]

    def get_result_payload(self, job_id: str) -> Optional[Dict]:
        """从 job 日志中的 [RESULT_JSON] 标记解析结构化结果。"""
        job = self.get_job(job_id)
        if not job or not job.log_file:
            return None

        log_path = Path(job.log_file)
        if not log_path.exists():
            return None

        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                for raw_line in reversed(f.readlines()):
                    line = raw_line.strip()
                    if not line.startswith(RESULT_JSON_MARKER):
                        continue
                    payload_text = line[len(RESULT_JSON_MARKER):].strip()
                    if not payload_text:
                        return None
                    return json.loads(payload_text)
        except Exception as exc:
            logger.warning(f"解析 job 结果失败: job={job_id}, error={exc}")
        return None

    def delete_job(self, job_id: str) -> bool:
        """删除任务记录（仅删除已完成/失败/取消的任务）"""
        job = self.get_job(job_id)
        if not job:
            return False
        
        # 不允许删除运行中的任务
        if job.status == JobStatus.RUNNING:
            return False
        
        # 删除日志文件
        if job.log_file and Path(job.log_file).exists():
            try:
                Path(job.log_file).unlink()
            except Exception:
                pass  # 忽略删除日志失败
        
        # 从数据库删除
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM web_jobs WHERE job_id = ?", (job_id,))
        
        return True
    
    def _row_to_job(self, row) -> WebJob:
        """将数据库行转换为 WebJob 对象"""
        # upload_cron 列可能不存在（旧数据库），安全读取
        try:
            upload_cron = row['upload_cron']
        except (IndexError, KeyError):
            upload_cron = None
        
        # concurrency 列可能不存在（旧数据库），安全读取
        try:
            concurrency = row['concurrency'] or 1
        except (IndexError, KeyError):
            concurrency = 1
        
        # fail_fast 列可能不存在（旧数据库），安全读取
        try:
            fail_fast = bool(row['fail_fast'])
        except (IndexError, KeyError):
            fail_fast = False

        # cancel_requested 列可能不存在（旧数据库），安全读取
        try:
            cancel_requested = bool(row['cancel_requested'])
        except (IndexError, KeyError):
            cancel_requested = False
        
        # task_type 列可能不存在（旧数据库），安全读取
        try:
            task_type = row['task_type'] or 'process'
        except (IndexError, KeyError):
            task_type = 'process'
        
        # task_params 列可能不存在（旧数据库），安全读取
        try:
            task_params_raw = row['task_params'] or '{}'
            task_params = json.loads(task_params_raw) if isinstance(task_params_raw, str) else task_params_raw
        except (IndexError, KeyError):
            task_params = {}
        
        return WebJob(
            job_id=row['job_id'],
            video_ids=json.loads(row['video_ids']),
            steps=json.loads(row['steps']),
            gpu_device=row['gpu_device'] or 'auto',
            force=bool(row['force']),
            status=JobStatus(row['status']),
            pid=row['pid'],
            log_file=self._log_here(row['log_file']),
            progress=row['progress'] or 0.0,
            error=row['error'],
            created_at=datetime.fromisoformat(row['created_at']) if row['created_at'] else None,
            started_at=datetime.fromisoformat(row['started_at']) if row['started_at'] else None,
            finished_at=datetime.fromisoformat(row['finished_at']) if row['finished_at'] else None,
            upload_cron=upload_cron,
            concurrency=concurrency,
            fail_fast=fail_fast,
            task_type=task_type,
            task_params=task_params,
            cancel_requested=cancel_requested,
            owner=row['owner'],
        )
