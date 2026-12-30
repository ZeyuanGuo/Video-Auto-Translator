"""
数据库操作层（连接由 db_engine 提供，SQLite 与 PostgreSQL 共用同一套语句）

子阶段独立化设计：
- 每个细粒度阶段（WHISPER, SPLIT, OPTIMIZE, TRANSLATE 等）都有独立的任务记录
- 支持 Playlist 管理
- 支持数据库迁移（当前版本 v5）

路径管理（v5+）：
- Video.output_dir 不再存储在数据库中（列保留但值为 NULL）
- 运行时由 output_base_dir / video_id 计算（output_base_dir 来自 config.storage.output_dir）
- Database 构造时必须传入 output_base_dir，_row_to_video 透明解析
- video_id 是视频的唯一标识（PRIMARY KEY），同时决定输出目录名，必须非空
"""
import json
import time
import threading
import os
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Dict, Any, Set
from contextlib import contextmanager

from .models import (
    Video, Task, Playlist, SourceType, TaskStep, TaskStatus,
    DEFAULT_STAGE_SEQUENCE, STAGE_DEPENDENCIES,
    SATISFIED_TASK_STATUS_VALUES, is_task_status_satisfied,
)
from . import db_engine
from .storage import Storage
from .utils import process
from .utils.logger import setup_logger

logger = setup_logger("database")

# 当前数据库版本
DB_VERSION = 9

# SQLite 并发配置
# 高并发场景（20+ 线程 + WebUI 进程）需要足够长的超时
_BACKUP_DIR, _BACKUP_COUNT = "_database_backups", 7
_DB_CONNECT_TIMEOUT_S = 120     # 等待其他写入者释放锁的时间（秒）
_DB_RETRY_ATTEMPTS = 5          # 应用层重试次数（busy_timeout 超时后的最后防线）
_DB_RETRY_BASE_DELAY = 1.0      # 重试基础延迟（秒），指数退避

# 已完成初始化的数据库路径集合（避免多线程重复跑 DDL 竞争写锁）
_initialized_databases: set = set()
_init_lock = threading.Lock()


def _process_identity(pid: int) -> str:
    """进程启动标记，避免把被系统重复使用的进程号当成原来的进程。"""
    return process.identity(pid)


class Database:
    """数据库管理类"""
    
    def __init__(self, db_path: str, output_base_dir: str = ""):
        """初始化数据库
        
        Args:
            db_path: 数据库文件路径
            output_base_dir: 视频输出根目录（来自 config.storage.output_dir）。
                Video.output_dir 不再存储在数据库中，而是运行时由
                output_base_dir / video_id 计算得出。
                必须传入，否则 Video.output_dir 将为 None。
        """
        if db_engine.is_server(db_path):
            self.db_path = str(db_path)
        else:
            self.db_path = Path(db_path).expanduser()
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_base_dir = output_base_dir
        self.storage = Storage.at(output_base_dir) if output_base_dir else None
        # 同一进程中多个 Database 实例指向同一路径时，只做一次 DDL 初始化
        # 避免 20 个线程同时跑 _init_database 竞争写锁
        db_key = str(self.db_path)
        if db_key not in _initialized_databases:
            with _init_lock:
                if db_key not in _initialized_databases:
                    self._init_database()
                    _initialized_databases.add(db_key)
        db_engine.ensure_heartbeat(self.db_path)
    
    @contextmanager
    def get_connection(self):
        """获取数据库连接的上下文管理器
        
        WAL 模式在 _init_database 中设置（持久化，无需每次连接设置）。
        """
        conn = db_engine.connect(self.db_path, timeout=_DB_CONNECT_TIMEOUT_S)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    
    def backup_daily(self) -> Optional[Path]:
        """每天在存储里留一份数据库副本，保留最近 7 份。返回新副本的位置，不需要备份时返回 None。

        PostgreSQL 用它自带的 pg_dump 备份，这里只处理 SQLite。
        """
        if db_engine.is_server(self.db_path) or self.storage is None or self.storage.state() != "ready":
            return None
        folder = self.storage.root / _BACKUP_DIR
        target = folder / f"database-{datetime.now():%Y%m%d}.db"
        if target.exists():
            return None
        with self.storage.writing(target, size_hint=self.db_path.stat().st_size) as staged:
            db_engine.copy_database(self.db_path, staged)
        for old in sorted(folder.glob("database-*.db"))[:-_BACKUP_COUNT]:
            old.unlink()
        logger.info(f"数据库已备份: {target.name}")
        return target

    def _owner_marker(self, pid: int) -> str:
        """写入任务记录的进程标识；几台机器共用数据库时带上机器标识。"""
        if db_engine.is_server(self.db_path):
            return db_engine.owner_marker(self.db_path, pid)
        return _process_identity(pid)

    def _retry_on_locked(self, func, *args, **kwargs):
        """对数据库写操作进行重试，处理高并发下的 database is locked
        
        busy_timeout (120s) + connect timeout (120s) 已覆盖绝大多数场景。
        此方法作为最后防线：当超时后仍获取不到锁，在应用层重试整个事务。
        """
        last_err = None
        for attempt in range(_DB_RETRY_ATTEMPTS):
            try:
                return func(*args, **kwargs)
            except db_engine.OperationalError as e:
                if "locked" not in str(e).lower():
                    raise
                last_err = e
                delay = _DB_RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning(
                    f"数据库锁冲突（第{attempt+1}次/{_DB_RETRY_ATTEMPTS}），"
                    f"{delay:.1f}s 后重试: {e}"
                )
                time.sleep(delay)
        raise type(last_err)(
            f"数据库锁冲突，{_DB_RETRY_ATTEMPTS}次重试后仍失败"
        ) from last_err
    
    def _init_database(self):
        """初始化数据库表结构"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            db_engine.prepare_database(conn)
            
            # 创建版本表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS db_version (
                    version INTEGER PRIMARY KEY
                )
            """)
            
            # 获取当前版本
            cursor.execute("SELECT version FROM db_version LIMIT 1")
            row = cursor.fetchone()
            current_version = row['version'] if row else 0
            
            # 创建videos表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS videos (
                    id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    title TEXT,
                    output_dir TEXT,
                    metadata TEXT,
                    created_at TIMESTAMP NOT NULL,
                    updated_at TIMESTAMP NOT NULL,
                    playlist_id TEXT,
                    playlist_index INTEGER,
                    FOREIGN KEY (playlist_id) REFERENCES playlists(id)
                )
            """)
            
            # 创建playlists表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS playlists (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    channel TEXT,
                    channel_id TEXT,
                    video_count INTEGER DEFAULT 0,
                    last_synced_at TIMESTAMP,
                    created_at TIMESTAMP NOT NULL,
                    updated_at TIMESTAMP NOT NULL,
                    metadata TEXT
                )
            """)
            
            # 创建tasks表（细粒度阶段）
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    step TEXT NOT NULL,
                    status TEXT NOT NULL,
                    gpu_id INTEGER,
                    started_at TIMESTAMP,
                    completed_at TIMESTAMP,
                    error_message TEXT,
                    owner_pid INTEGER,
                    owner_started_at TIMESTAMP,
                    heartbeat_at TIMESTAMP,
                    FOREIGN KEY (video_id) REFERENCES videos(id)
                )
            """)
            
            # 执行迁移（先迁移再创建索引，确保列存在）
            if current_version < DB_VERSION:
                self._migrate_database(conn, current_version, DB_VERSION)
                
                # 更新版本
                cursor.execute("DELETE FROM db_version")
                cursor.execute("INSERT INTO db_version (version) VALUES (?)", (DB_VERSION,))

            # Older long-running workers can still write terminal rows after a
            # migration. Keep this idempotent repair on every initialization so
            # Web/Watch status never depends on which worker wrote the row.
            cursor.execute(
                """UPDATE tasks
                   SET completed_at = COALESCE(started_at, ?)
                   WHERE status IN ('completed', 'failed', 'skipped')
                     AND completed_at IS NULL""", (datetime.now(),)
            )
            
            # 创建索引（迁移后执行，确保所有列都存在）
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_video_id ON tasks(video_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_status ON tasks(status)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_step_status ON tasks(step, status)")
            
            # playlist_id 索引只在列存在时创建
            try:
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_playlist_id ON videos(playlist_id)")
            except db_engine.OperationalError:
                pass  # 列不存在时跳过
    
    def _migrate_database(self, conn, from_version: int, to_version: int):
        """执行数据库迁移"""
        cursor = conn.cursor()
        
        if from_version < 2:
            # 迁移 v1 -> v2: 添加 playlist 相关字段
            logger.info("执行数据库迁移 v1 -> v2")
            
            # 添加 videos 表的 playlist 字段（如果不存在）
            try:
                cursor.execute("ALTER TABLE videos ADD COLUMN playlist_id TEXT")
            except db_engine.OperationalError:
                pass  # 字段已存在
            
            try:
                cursor.execute("ALTER TABLE videos ADD COLUMN playlist_index INTEGER")
            except db_engine.OperationalError:
                pass
            
            # 迁移旧的 ASR/TRANSLATE 任务到新的细粒度阶段
            # ASR -> WHISPER + SPLIT（复制记录并更新 step）
            cursor.execute("SELECT video_id, status, error_message, started_at, completed_at FROM tasks WHERE step = 'asr'")
            asr_tasks = cursor.fetchall()
            for row in asr_tasks:
                video_id, status, error_message, started_at, completed_at = row['video_id'], row['status'], row['error_message'], row['started_at'], row['completed_at']
                # 插入 WHISPER 记录
                cursor.execute("""
                    INSERT INTO tasks (video_id, step, status, error_message, started_at, completed_at)
                    VALUES (?, 'whisper', ?, ?, ?, ?) ON CONFLICT DO NOTHING
                """, (video_id, status, error_message, started_at, completed_at))
                # 插入 SPLIT 记录
                cursor.execute("""
                    INSERT INTO tasks (video_id, step, status, error_message, started_at, completed_at)
                    VALUES (?, 'split', ?, ?, ?, ?) ON CONFLICT DO NOTHING
                """, (video_id, status, error_message, started_at, completed_at))
            
            # TRANSLATE -> OPTIMIZE + TRANSLATE
            cursor.execute("SELECT video_id, status, error_message, started_at, completed_at FROM tasks WHERE step = 'translate'")
            translate_tasks = cursor.fetchall()
            for row in translate_tasks:
                video_id, status, error_message, started_at, completed_at = row['video_id'], row['status'], row['error_message'], row['started_at'], row['completed_at']
                # 插入 OPTIMIZE 记录
                cursor.execute("""
                    INSERT INTO tasks (video_id, step, status, error_message, started_at, completed_at)
                    VALUES (?, 'optimize', ?, ?, ?, ?) ON CONFLICT DO NOTHING
                """, (video_id, status, error_message, started_at, completed_at))
                # 更新原 translate 记录保持不变（已经是 translate）
            
            # 删除旧的 asr 记录（已拆分为 whisper + split）
            cursor.execute("DELETE FROM tasks WHERE step = 'asr'")
            
            logger.info("数据库迁移 v1 -> v2 完成")
        
        if from_version < 3:
            # 迁移 v2 -> v3: 添加 playlist_videos 关联表（多对多）
            logger.info("执行数据库迁移 v2 -> v3: 添加 playlist_videos 关联表")
            
            # 创建关联表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS playlist_videos (
                    playlist_id TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    playlist_index INTEGER,
                    upload_order_index INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (playlist_id, video_id),
                    FOREIGN KEY (playlist_id) REFERENCES playlists(id),
                    FOREIGN KEY (video_id) REFERENCES videos(id)
                )
            """)
            
            # 迁移现有数据：从 videos.playlist_id 迁移到 playlist_videos
            cursor.execute("""
                INSERT INTO playlist_videos (playlist_id, video_id, playlist_index, upload_order_index)
                SELECT playlist_id, id, playlist_index,
                       CAST(json_extract(metadata, '$.upload_order_index') AS INTEGER)
                FROM videos
                WHERE playlist_id IS NOT NULL
                ON CONFLICT DO NOTHING
            """)
            
            # 创建索引
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_pv_playlist ON playlist_videos(playlist_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_pv_video ON playlist_videos(video_id)")
            
            logger.info("数据库迁移 v2 -> v3 完成")
        
        if from_version < 4:
            # 迁移 v3 -> v4: 添加 processing_notes 字段
            logger.info("执行数据库迁移 v3 -> v4: 添加 processing_notes 字段")
            try:
                cursor.execute("ALTER TABLE videos ADD COLUMN processing_notes TEXT DEFAULT '[]'")
            except db_engine.OperationalError:
                pass  # 字段已存在
            logger.info("数据库迁移 v3 -> v4 完成")
        
        if from_version < 5:
            # 迁移 v4 -> v5: 清空 output_dir 列
            # output_dir 不再存储绝对路径，改为运行时由 config.storage.output_dir / video_id 计算。
            # 这消除了数据库与特定机器路径的耦合。
            logger.info("执行数据库迁移 v4 -> v5: 清空 output_dir（改为运行时计算）")
            # 记录迁移前的状态以便审计
            cursor.execute("SELECT COUNT(*) as cnt FROM videos WHERE output_dir IS NOT NULL")
            affected = cursor.fetchone()['cnt']
            cursor.execute("UPDATE videos SET output_dir = NULL")
            logger.info(f"数据库迁移 v4 -> v5 完成: 清空 {affected} 条 output_dir 记录")
        
        if from_version < 6:
            # 迁移 v5 -> v6: 回填现有视频的 stage_models
            # 为已完成相关阶段但缺少 stage_models 的视频补充历史配置信息。
            # 这些是迁移前所有视频使用的已知默认配置。
            logger.info("执行数据库迁移 v5 -> v6: 回填 stage_models")
            
            # 历史默认配置（迁移前所有视频使用的配置）
            legacy_stage_models = {
                'whisper': {
                    'model': 'large-v3',
                    'backend': 'faster-whisper',
                    'language': 'ja',
                    'device': 'cuda',
                    'compute_type': 'float32',
                    'vad_filter': False,
                    'beam_size': 7,
                },
                'split': {
                    'model': 'gpt-4o-mini',
                    'mode': 'sentence',
                    'max_words_cjk': 40,
                    'enable_chunking': True,
                    'custom_prompt': '',
                },
                'optimize': {
                    'model': 'gemini-3-flash-preview',
                    'batch_size': 100,
                    'thread_num': 10,
                    'custom_prompt': 'fubuki',
                },
                'translate': {
                    'model': 'gemini-3-flash-preview',
                    'enable_reflect': True,
                    'batch_size': 100,
                    'thread_num': 10,
                    'custom_prompt': 'fubuki',
                    'enable_context': True,
                },
            }
            
            # 查找所有视频，检查哪些需要回填
            cursor.execute("SELECT id, metadata FROM videos")
            backfill_count = 0
            for row in cursor.fetchall():
                video_id = row['id']
                metadata_str = row['metadata']
                metadata = json.loads(metadata_str) if metadata_str else {}
                
                # 跳过已有 stage_models 的视频
                if metadata.get('stage_models'):
                    continue
                
                # 检查该视频哪些阶段已完成，只回填已完成阶段的配置
                stage_models = {}
                for stage_name in ['whisper', 'split', 'optimize', 'translate']:
                    cursor.execute("""
                        SELECT status FROM tasks
                        WHERE video_id = ? AND step = ?
                        ORDER BY id DESC LIMIT 1
                    """, (video_id, stage_name))
                    task_row = cursor.fetchone()
                    if task_row and task_row['status'] == 'completed':
                        stage_models[stage_name] = legacy_stage_models[stage_name]
                
                if stage_models:
                    metadata['stage_models'] = stage_models
                    cursor.execute(
                        "UPDATE videos SET metadata = ? WHERE id = ?",
                        (json.dumps(metadata, ensure_ascii=False), video_id)
                    )
                    backfill_count += 1
            
            logger.info(f"数据库迁移 v5 -> v6 完成: 回填 {backfill_count} 个视频的 stage_models")
        
        if from_version < 7:
            # 迁移 v6 -> v7: 添加 watch_sessions 和 watch_rounds 表
            logger.info("执行数据库迁移 v6 -> v7: 添加 Watch 模式状态表")
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS watch_sessions (
                    session_id TEXT PRIMARY KEY,
                    playlist_ids TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'running',
                    pid INTEGER,
                    config TEXT,
                    started_at TIMESTAMP NOT NULL,
                    last_check_at TIMESTAMP,
                    next_check_at TIMESTAMP,
                    total_rounds INTEGER DEFAULT 0,
                    total_new_found INTEGER DEFAULT 0,
                    total_jobs_submitted INTEGER DEFAULT 0,
                    error TEXT,
                    stopped_at TIMESTAMP
                )
            """)
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS watch_rounds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    round_number INTEGER NOT NULL,
                    playlist_id TEXT NOT NULL,
                    started_at TIMESTAMP NOT NULL,
                    finished_at TIMESTAMP,
                    new_videos_found INTEGER DEFAULT 0,
                    jobs_submitted INTEGER DEFAULT 0,
                    submitted_video_ids TEXT,
                    submitted_job_ids TEXT,
                    retry_video_ids TEXT,
                    error TEXT,
                    FOREIGN KEY (session_id) REFERENCES watch_sessions(session_id)
                )
            """)
            
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_wr_session ON watch_rounds(session_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_ws_status ON watch_sessions(status)")
            
            logger.info("数据库迁移 v6 -> v7 完成")

        if from_version < 8:
            logger.info("执行数据库迁移 v7 -> v8: 添加任务 owner/heartbeat 字段")
            for column, definition in (
                ("owner_pid", "INTEGER"),
                ("owner_started_at", "TIMESTAMP"),
                ("heartbeat_at", "TIMESTAMP"),
            ):
                try:
                    cursor.execute(f"ALTER TABLE tasks ADD COLUMN {column} {definition}")
                except db_engine.OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():
                        raise
            logger.info("数据库迁移 v7 -> v8 完成")

        if from_version < 9:
            logger.info("执行数据库迁移 v8 -> v9: 补齐终态任务结束时间")
            cursor.execute(
                """UPDATE tasks
                   SET completed_at = COALESCE(started_at, ?)
                   WHERE status IN ('completed', 'failed', 'skipped')
                     AND completed_at IS NULL""", (datetime.now(),)
            )
            logger.info("数据库迁移 v8 -> v9 完成")
    
    def add_video(self, video: Video) -> None:
        """添加视频记录；视频已存在时只更新来源和标题。

        已存在的视频保留投稿信息、处理备注、创建时间等全部内容，重复添加不会丢数据。
        
        output_dir 不写入数据库（存 NULL），运行时由 output_base_dir / id 计算。
        video.id 必须非空且在 videos 表中唯一（PRIMARY KEY 约束）。
        """
        # video_id 约束：非空、非纯空白
        assert video.id and video.id.strip(), (
            f"video.id 不能为空: got {video.id!r}。"
            "video_id 是视频的唯一标识，也决定输出目录名。"
        )
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO videos
                (id, source_type, source_url, title, output_dir, metadata, created_at, updated_at, playlist_id, playlist_index, processing_notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    source_type = excluded.source_type,
                    source_url = excluded.source_url,
                    title = COALESCE(NULLIF(excluded.title, ''), videos.title),
                    updated_at = excluded.updated_at
            """, (
                video.id,
                video.source_type.value,
                video.source_url,
                video.title,
                None,  # output_dir 不再存储，运行时由 output_base_dir / id 计算
                json.dumps(video.metadata, ensure_ascii=False),
                video.created_at,
                video.updated_at,
                video.playlist_id,
                video.playlist_index,
                json.dumps(video.processing_notes, ensure_ascii=False),
            ))
    
    def get_video(self, video_id: str) -> Optional[Video]:
        """获取视频记录"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM videos WHERE id = ?", (video_id,))
            row = cursor.fetchone()
            
            if row:
                return self._row_to_video(row)
            return None
    
    def require_storage(self, wait: bool = False) -> None:
        """确认视频存储可用；以前处理过视频而存储里什么都没有时抛 StorageOffline。wait 表示先等它恢复。"""
        if self.storage is None:
            return
        with self.get_connection() as conn:
            any_done = conn.execute(
                "SELECT 1 FROM tasks WHERE step = 'download' AND status = 'completed' LIMIT 1").fetchone() is not None
        (self.storage.wait_online if wait else self.storage.require_online)(expect_files=any_done)

    def _row_to_video(self, row) -> Video:
        """将数据库行转换为 Video 对象
        
        output_dir 不再从数据库读取，而是由 output_base_dir / video_id 计算。
        这确保路径始终与当前 config 一致，不受历史绝对路径影响。
        """
        video_id = row['id']
        # 运行时计算 output_dir，由存储层决定文件实际在哪
        if self.storage is not None:
            resolved_output_dir = str(self.storage.video_dir(video_id))
        else:
            # output_base_dir 未设置时的降级（不应发生于正常流程）
            resolved_output_dir = row['output_dir']
            if resolved_output_dir:
                logger.warning(
                    f"output_base_dir 未设置，使用数据库中的原始路径: {resolved_output_dir}。"
                    "请确保 Database 初始化时传入 output_base_dir。"
                )
        return Video(
            id=video_id,
            source_type=SourceType(row['source_type']),
            source_url=self.storage.here(row['source_url']) if self.storage else row['source_url'],
            title=row['title'],
            output_dir=resolved_output_dir,
            metadata=json.loads(row['metadata']) if row['metadata'] else {},
            created_at=datetime.fromisoformat(row['created_at']),
            updated_at=datetime.fromisoformat(row['updated_at']),
            processing_notes=json.loads(row['processing_notes']) if 'processing_notes' in row.keys() and row['processing_notes'] else [],
            playlist_id=row['playlist_id'] if 'playlist_id' in row.keys() else None,
            playlist_index=row['playlist_index'] if 'playlist_index' in row.keys() else None
        )
    
    def patch_metadata(self, video_id: str, changes: Dict[str, Any]) -> None:
        """只修改 metadata 中给出的字段，其余保持数据库里的最新内容。

        投稿信息（bilibili_ 开头的字段）只能用这个方法修改。
        bilibili_ops 按操作名合并，不同操作的记录互不覆盖。
        """
        def _do_patch():
            with self.get_connection() as conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute("SELECT metadata FROM videos WHERE id = ?", (video_id,)).fetchone()
                if row is None:
                    return
                metadata = json.loads(row['metadata']) if row['metadata'] else {}
                merged = {**metadata, **changes}
                if 'bilibili_ops' in changes:
                    merged['bilibili_ops'] = {
                        **(metadata.get('bilibili_ops') or {}), **(changes['bilibili_ops'] or {})
                    }
                conn.execute("UPDATE videos SET metadata = ?, updated_at = ? WHERE id = ?",
                             (json.dumps(merged, ensure_ascii=False), datetime.now(), video_id))
        self._retry_on_locked(_do_patch)

    @staticmethod
    def _keep_publication(conn, video_id: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """整份写回 metadata 时，数据库里已有的投稿信息以数据库为准。

        调用方手里的 metadata 可能是几小时前读出的，期间视频也许已由另一个进程投稿。
        """
        row = conn.execute("SELECT metadata FROM videos WHERE id = ?", (video_id,)).fetchone()
        stored = json.loads(row['metadata']) if row and row['metadata'] else {}
        return {**metadata, **{k: v for k, v in stored.items() if k.startswith('bilibili_') or k == 'uploaded_at'}}

    def update_video(self, video_id: str, **kwargs) -> None:
        """更新视频记录。投稿信息（metadata 中 bilibili_ 开头的已有字段）用 patch_metadata 修改。"""
        # output_dir 不再通过 update_video 更新（运行时由 config 计算）
        allowed_fields = {'title', 'metadata', 'processing_notes', 'playlist_id', 'playlist_index'}
        updates = {k: v for k, v in kwargs.items() if k in allowed_fields}
        
        if not updates:
            return
        
        updates['updated_at'] = datetime.now()
        
        if 'processing_notes' in updates:
            updates['processing_notes'] = json.dumps(updates['processing_notes'], ensure_ascii=False)
        
        set_clause = ', '.join(f"{k} = ?" for k in updates.keys())
        
        def _do_update():
            values = dict(updates)
            with self.get_connection() as conn:
                if 'metadata' in values:
                    conn.execute("BEGIN IMMEDIATE")
                    values['metadata'] = json.dumps(
                        self._keep_publication(conn, video_id, values['metadata'] or {}), ensure_ascii=False)
                conn.execute(f"UPDATE videos SET {set_clause} WHERE id = ?", [*values.values(), video_id])
        self._retry_on_locked(_do_update)
    
    def add_processing_note(self, video_id: str, stage: str, message: str) -> None:
        """追加一条处理警告到视频的 processing_notes
        
        用于记录非致命但影响质量的问题（如优化阶段部分片段失败）。
        
        Args:
            video_id: 视频 ID
            stage: 发生问题的阶段名（如 'optimize'）
            message: 警告信息
        """
        video = self.get_video(video_id)
        if video is None:
            logger.warning(f"add_processing_note: 视频 {video_id} 不存在")
            return
        
        notes = list(video.processing_notes)
        notes.append({"stage": stage, "message": message})
        self.update_video(video_id, processing_notes=notes)
    
    def clear_processing_notes(self, video_id: str) -> None:
        """清空视频的 processing_notes（重新处理时调用）"""
        self.update_video(video_id, processing_notes=[])
    
    def list_videos(self, source_type: Optional[SourceType] = None, playlist_id: Optional[str] = None) -> List[Video]:
        """列出视频
        
        Args:
            source_type: 按来源类型过滤
            playlist_id: 按 Playlist 过滤（使用关联表，支持多对多）
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            if playlist_id:
                # 使用关联表查询（多对多）
                query = """
                    SELECT v.*, pv.playlist_index as pv_index, pv.upload_order_index as pv_order_index
                    FROM videos v
                    INNER JOIN playlist_videos pv ON v.id = pv.video_id
                    WHERE pv.playlist_id = ?
                """
                params = [playlist_id]
                if source_type:
                    query += " AND v.source_type = ?"
                    params.append(source_type.value)
                query += " ORDER BY pv.playlist_index ASC"
                cursor.execute(query, params)
                
                videos = []
                for row in cursor.fetchall():
                    video = self._row_to_video(row)
                    # 使用关联表中的索引覆盖
                    if row['pv_index'] is not None:
                        video.playlist_index = row['pv_index']
                    videos.append(video)
                return videos
            else:
                # 不按 playlist 过滤时，普通查询
                query = "SELECT * FROM videos WHERE 1=1"
                params = []
                if source_type:
                    query += " AND source_type = ?"
                    params.append(source_type.value)
                query += " ORDER BY created_at DESC"
                cursor.execute(query, params)
                return [self._row_to_video(row) for row in cursor.fetchall()]
    
    def list_videos_paginated(
        self,
        page: int = 1,
        per_page: int = 50,
        status: Optional[str] = None,
        search: Optional[str] = None,
        playlist_id: Optional[str] = None,
        stage_filters: Optional[Dict[str, str]] = None,
        sort_by: Optional[str] = None,
        sort_order: str = "desc",
        exclude_video_ids: Optional[set] = None
    ) -> Dict[str, Any]:
        """分页列出视频（SQL 层面过滤，避免全量加载）
        
        Args:
            page: 页码（1-based）
            per_page: 每页数量
            status: 状态过滤 ('completed', 'failed', 'running', None=全部)
            search: 搜索关键词（匹配标题/频道/ID）
            playlist_id: Playlist 过滤
            stage_filters: 阶段级过滤（AND 逻辑），如 {"download": "failed", "whisper": "pending"}
                           支持的状态值: 'pending'（就绪待运行）, 'completed', 'failed'
            sort_by: 排序字段 ('title', 'duration', 'progress', 'upload_date', 'created_at')
            sort_order: 排序方向 ('asc' 或 'desc'，默认 'desc')
            exclude_video_ids: 要排除的视频 ID 集合（用于隐藏正在被 task 处理的视频）
            
        Returns:
            {'videos': List[Video], 'total': int, 'page': int, 'total_pages': int}
        """
        total_steps = len(DEFAULT_STAGE_SEQUENCE)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # 基础查询：根据是否有 playlist_id 决定 JOIN
            if playlist_id:
                base_from = """
                    FROM videos v
                    INNER JOIN playlist_videos pv ON v.id = pv.video_id AND pv.playlist_id = ?
                """
                base_params = [playlist_id]
                default_order = "ORDER BY pv.playlist_index ASC"
            else:
                base_from = "FROM videos v"
                base_params = []
                default_order = "ORDER BY v.created_at DESC"
            
            satisfied_status_sql = "', '".join(SATISFIED_TASK_STATUS_VALUES)

            # 服务端排序：将前端列名映射到 SQL 表达式
            sort_dir = "ASC" if sort_order == "asc" else "DESC"
            SORT_COLUMN_MAP = {
                "title": f"v.title {sort_dir}",
                "duration": f"CAST(COALESCE(NULLIF(JSON_EXTRACT(v.metadata, '$.duration'), ''), '0') AS REAL) {sort_dir}",
                "progress": None,  # 需要子查询，单独处理
                "upload_date": f"COALESCE(JSON_EXTRACT(v.metadata, '$.upload_date'), '') {sort_dir}",
                "created_at": f"v.created_at {sort_dir}",
            }
            if sort_by and sort_by in SORT_COLUMN_MAP:
                if sort_by == "progress":
                    # 进度排序需要子查询计算 satisfied_count（completed/skipped）
                    order_by = f"""ORDER BY (
                        SELECT COUNT(*) FROM (
                            SELECT video_id, status,
                                   ROW_NUMBER() OVER (PARTITION BY video_id, step ORDER BY id DESC) as rn
                            FROM tasks WHERE video_id = v.id
                        ) t WHERE t.rn = 1 AND t.status IN ('{satisfied_status_sql}')
                    ) {sort_dir}"""
                else:
                    order_by = f"ORDER BY {SORT_COLUMN_MAP[sort_by]}"
            else:
                order_by = default_order
            
            # 构建 WHERE 条件
            where_clauses = []
            where_params = []
            
            # 排除指定视频（用于隐藏正在被 task 处理的视频）
            if exclude_video_ids:
                placeholders = ",".join("?" for _ in exclude_video_ids)
                where_clauses.append(f"v.id NOT IN ({placeholders})")
                where_params.extend(list(exclude_video_ids))
            
            # 搜索过滤
            if search:
                where_clauses.append("""
                    (v.title LIKE ? OR v.id LIKE ? OR 
                     json_extract(v.metadata, '$.channel') LIKE ? OR
                     json_extract(v.metadata, '$.translated.title_translated') LIKE ?)
                """)
                pattern = f"%{search}%"
                where_params.extend([pattern, pattern, pattern, pattern])
            
            # 状态过滤（需要 JOIN tasks 表）
            if status:
                # unavailable 视频的排除条件（unavailable 只在 status='unavailable' 时显示）
                unavailable_exclude = "CAST(COALESCE(JSON_EXTRACT(v.metadata, '$.unavailable'), '0') AS TEXT) NOT IN ('1', 'true')"
                # 子查询：计算每个视频的状态
                status_subquery = f"""
                    v.id IN (
                        SELECT vs.video_id FROM (
                            SELECT 
                                lt.video_id,
                                SUM(CASE WHEN lt.status IN ('{satisfied_status_sql}') THEN 1 ELSE 0 END) as satisfied_count,
                                SUM(CASE WHEN lt.status = 'failed' THEN 1 ELSE 0 END) as failed_count,
                                SUM(CASE WHEN lt.status = 'running' THEN 1 ELSE 0 END) as running_count
                            FROM (
                                SELECT video_id, step, status,
                                       ROW_NUMBER() OVER (PARTITION BY video_id, step ORDER BY id DESC) as rn
                                FROM tasks
                            ) lt
                            WHERE lt.rn = 1
                            GROUP BY lt.video_id
                        ) vs
                        WHERE {
                            f"vs.satisfied_count >= {total_steps}" if status == 'completed' else
                            "vs.failed_count > 0" if status == 'failed' else
                            "vs.running_count > 0" if status == 'running' else
                            f"vs.satisfied_count > 0 AND vs.satisfied_count < {total_steps} AND vs.failed_count = 0 AND vs.running_count = 0" if status == 'partial_completed' else
                            f"vs.satisfied_count < {total_steps} AND vs.failed_count = 0 AND vs.running_count = 0" if status == 'pending' else "1=1"
                        }
                    )
                """
                if status == 'unavailable':
                    # 只显示 unavailable 视频
                    where_clauses.append("CAST(JSON_EXTRACT(v.metadata, '$.unavailable') AS TEXT) IN ('1', 'true')")
                elif status == 'pending':
                    # pending 还包括完全没有 task 记录的视频，排除 unavailable
                    where_clauses.append(f"""
                        ({status_subquery} OR v.id NOT IN (SELECT DISTINCT video_id FROM tasks))
                        AND {unavailable_exclude}
                    """)
                else:
                    # completed/failed/running/partial_completed：排除 unavailable
                    where_clauses.append(status_subquery)
                    where_clauses.append(unavailable_exclude)
            
            # 阶段级过滤（AND 逻辑）
            if stage_filters:
                for step_name, step_status in stage_filters.items():
                    if step_status == 'completed':
                        # 该阶段最新任务为 satisfied（completed/skipped）
                        where_clauses.append("""
                            v.id IN (
                                SELECT t_sf.video_id FROM (
                                    SELECT video_id, status,
                                           ROW_NUMBER() OVER (PARTITION BY video_id ORDER BY id DESC) as rn
                                    FROM tasks WHERE step = ?
                                ) t_sf WHERE t_sf.rn = 1 AND t_sf.status IN ('completed', 'skipped')
                            )
                        """)
                        where_params.append(step_name)
                    elif step_status == 'failed':
                        # 该阶段最新任务为 failed
                        where_clauses.append("""
                            v.id IN (
                                SELECT t_sf.video_id FROM (
                                    SELECT video_id, status,
                                           ROW_NUMBER() OVER (PARTITION BY video_id ORDER BY id DESC) as rn
                                    FROM tasks WHERE step = ?
                                ) t_sf WHERE t_sf.rn = 1 AND t_sf.status = 'failed'
                            )
                        """)
                        where_params.append(step_name)
                    elif step_status == 'pending':
                        # "pending" = 该阶段未完成/未失败 AND 所有前置阶段已完成
                        # 1) 该阶段没有 completed/skipped/failed/running 的最新记录
                        where_clauses.append("""
                            v.id NOT IN (
                                SELECT t_sf.video_id FROM (
                                    SELECT video_id, status,
                                           ROW_NUMBER() OVER (PARTITION BY video_id ORDER BY id DESC) as rn
                                    FROM tasks WHERE step = ?
                                ) t_sf WHERE t_sf.rn = 1
                                    AND t_sf.status IN ('completed', 'skipped', 'failed', 'running')
                            )
                        """)
                        where_params.append(step_name)
                        # 2) 所有前置阶段已完成（线性依赖链）
                        try:
                            step_enum = TaskStep(step_name)
                            prereqs = STAGE_DEPENDENCIES.get(step_enum, [])
                            for prereq in prereqs:
                                where_clauses.append("""
                                    v.id IN (
                                        SELECT t_sf.video_id FROM (
                                            SELECT video_id, status,
                                                   ROW_NUMBER() OVER (PARTITION BY video_id ORDER BY id DESC) as rn
                                            FROM tasks WHERE step = ?
                                        ) t_sf WHERE t_sf.rn = 1
                                            AND t_sf.status IN ('completed', 'skipped')
                                    )
                                """)
                                where_params.append(prereq.value)
                        except ValueError:
                            pass  # 未知阶段名，忽略前置条件
            
            where_sql = ""
            if where_clauses:
                where_sql = "WHERE " + " AND ".join(where_clauses)
            
            all_params = base_params + where_params
            
            # 计算总数
            count_sql = f"SELECT COUNT(*) as cnt {base_from} {where_sql}"
            cursor.execute(count_sql, all_params)
            total = cursor.fetchone()['cnt']
            
            # per_page=0 表示显示全部
            if per_page <= 0:
                per_page = total if total > 0 else 1
                total_pages = 1
                offset = 0
            else:
                total_pages = (total + per_page - 1) // per_page if total > 0 else 1
                offset = (page - 1) * per_page
            
            # 查询当前页数据
            if playlist_id:
                select_sql = f"""
                    SELECT v.*, pv.playlist_index as pv_index, pv.upload_order_index as pv_order_index
                    {base_from} {where_sql} {order_by}
                    LIMIT ? OFFSET ?
                """
            else:
                select_sql = f"""
                    SELECT v.*
                    {base_from} {where_sql} {order_by}
                    LIMIT ? OFFSET ?
                """
            
            cursor.execute(select_sql, all_params + [per_page, offset])
            
            videos = []
            for row in cursor.fetchall():
                video = self._row_to_video(row)
                if playlist_id and 'pv_index' in row.keys() and row['pv_index'] is not None:
                    video.playlist_index = row['pv_index']
                videos.append(video)
            
            return {
                'videos': videos,
                'total': total,
                'page': page,
                'per_page': per_page,
                'total_pages': total_pages
            }
    
    def add_task(self, task: Task) -> int:
        """添加任务记录"""
        result = [None]
        def _do_insert():
            with self.get_connection() as conn:
                cursor = conn.cursor()
                owner_pid = os.getpid() if task.status == TaskStatus.RUNNING else None
                owner_marker = self._owner_marker(owner_pid) if owner_pid else None
                now = datetime.now()
                heartbeat = now if owner_pid else None
                started_at = task.started_at or (now if owner_pid else None)
                completed_at = task.completed_at
                if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.SKIPPED):
                    completed_at = completed_at or now
                cursor.execute("""
                    INSERT INTO tasks 
                    (video_id, step, status, gpu_id, started_at, completed_at, error_message,
                     owner_pid, owner_started_at, heartbeat_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    task.video_id,
                    task.step.value,
                    task.status.value,
                    task.gpu_id,
                    started_at,
                    completed_at,
                    task.error_message,
                    owner_pid,
                    owner_marker,
                    heartbeat,
                ))
                result[0] = cursor.lastrowid
        self._retry_on_locked(_do_insert)
        return result[0]
    
    def get_task(self, video_id: str, step: TaskStep) -> Optional[Task]:
        """获取特定步骤的任务"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM tasks 
                WHERE video_id = ? AND step = ?
                ORDER BY id DESC LIMIT 1
            """, (video_id, step.value))
            row = cursor.fetchone()
            
            if row:
                return self._row_to_task(row)
            return None
    
    def get_tasks(self, video_id: str) -> List[Task]:
        """获取视频的所有任务"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM tasks WHERE video_id = ? ORDER BY id
            """, (video_id,))
            
            return [self._row_to_task(row) for row in cursor.fetchall()]
    
    def update_task_status(self, video_id: str, step: TaskStep, 
                          status: TaskStatus, **kwargs) -> None:
        """更新任务状态
        
        Args:
            video_id: 视频ID
            step: 任务步骤（细粒度阶段）
            status: 任务状态
            **kwargs: 可选参数，包括:
                - error_message: 错误信息
                - gpu_id: GPU编号
        """
        def _do_update():
            with self.get_connection() as conn:
                # Selection and first INSERT must be one write transaction;
                # otherwise simultaneous first updates create duplicate rows.
                conn.execute("BEGIN IMMEDIATE")
                cursor = conn.cursor()
                updates = {'status': status.value}
                now = db_engine.now(conn)
                if status == TaskStatus.RUNNING:
                    updates.update(
                        started_at=now,
                        owner_pid=os.getpid(),
                        owner_started_at=self._owner_marker(os.getpid()),
                        heartbeat_at=now,
                        completed_at=None,
                    )
                elif status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.SKIPPED):
                    updates.update(
                        completed_at=now,
                        owner_pid=None,
                        owner_started_at=None,
                        heartbeat_at=None,
                    )
                if status in (TaskStatus.RUNNING, TaskStatus.COMPLETED, TaskStatus.SKIPPED):
                    updates['error_message'] = None
                updates.update(kwargs)
                
                # 获取最新的该步骤任务
                cursor.execute("""
                    SELECT id FROM tasks 
                    WHERE video_id = ? AND step = ?
                    ORDER BY id DESC LIMIT 1
                """, (video_id, step.value))
                row = cursor.fetchone()
                
                if not row:
                    columns = ', '.join(updates)
                    placeholders = ', '.join('?' for _ in updates)
                    cursor.execute(
                        f"INSERT INTO tasks (video_id, step, {columns}) VALUES (?, ?, {placeholders})",
                        [video_id, step.value] + list(updates.values()),
                    )
                    return
                
                task_id = row['id']
                
                set_clause = ', '.join(f"{k} = ?" for k in updates.keys())
                values = list(updates.values()) + [task_id]
                
                cursor.execute(f"UPDATE tasks SET {set_clause} WHERE id = ?", values)
        
        self._retry_on_locked(_do_update)

    def heartbeat_task(self, video_id: str, step: TaskStep) -> None:
        """Refresh the owner heartbeat for a running task."""
        with self.get_connection() as conn:
            pid = os.getpid()
            marker = self._owner_marker(pid)
            conn.execute(
                """UPDATE tasks SET heartbeat_at = ?
                   WHERE video_id = ? AND step = ? AND status = 'running'
                     AND owner_pid = ? AND owner_started_at = ?""",
                (db_engine.now(conn), video_id, step.value, pid, marker),
            )

    def recover_stale_running_tasks(self, stale_after_seconds: int = 300) -> int:
        """Fail running tasks whose recorded owner is dead and heartbeat is stale."""
        recovered = 0
        with self.get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = db_engine.now(conn)
            rows = conn.execute(
                """SELECT id, owner_pid, owner_started_at, heartbeat_at FROM tasks
                   WHERE status = 'running'"""
            ).fetchall()
            for row in rows:
                # Missing metadata cannot prove that an old/direct CLI owner
                # has exited. Leave unowned rows for explicit reconciliation.
                if not row['owner_pid'] or not row['owner_started_at']:
                    continue
                heartbeat = row["heartbeat_at"]
                try:
                    age = (now - datetime.fromisoformat(str(heartbeat))).total_seconds()
                except (TypeError, ValueError):
                    age = stale_after_seconds + 1
                pid = row["owner_pid"]
                marker = str(row["owner_started_at"])
                if db_engine.owned_elsewhere(marker):
                    owner_alive = db_engine.remote_owner_alive(self.db_path, marker, int(pid))
                else:
                    owner_alive = self._owner_marker(int(pid)) == marker and process.is_alive(int(pid))
                if owner_alive or age < stale_after_seconds:
                    continue
                conn.execute(
                    """UPDATE tasks SET status = 'failed', completed_at = ?,
                       error_message = ?, owner_pid = NULL,
                       owner_started_at = NULL, heartbeat_at = NULL
                       WHERE id = ? AND status = 'running'""",
                    (now, "任务 owner 已退出且 heartbeat 超时，已自动回收", row["id"]),
                )
                recovered += 1
        return recovered
    
    def get_videos_by_task_status(self, step: Optional[TaskStep] = None, 
                                  status: Optional[TaskStatus] = None) -> List[str]:
        """根据任务状态获取视频ID列表"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            query = "SELECT DISTINCT video_id FROM tasks WHERE 1=1"
            params = []
            
            if step:
                query += " AND step = ?"
                params.append(step.value)
            
            if status:
                query += " AND status = ?"
                params.append(status.value)
            
            cursor.execute(query, params)
            return [row['video_id'] for row in cursor.fetchall()]
    
    def get_pending_steps(self, video_id: str) -> List[TaskStep]:
        """获取视频的待处理步骤（细粒度阶段）"""
        satisfied_steps = set()
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT step, status FROM (
                    SELECT step, status,
                           ROW_NUMBER() OVER (PARTITION BY step ORDER BY id DESC) as rn
                    FROM tasks
                    WHERE video_id = ?
                ) AS latest WHERE rn = 1
            """, (video_id,))
            
            for row in cursor.fetchall():
                try:
                    if is_task_status_satisfied(row['status']):
                        satisfied_steps.add(TaskStep(row['step']))
                except ValueError:
                    pass  # 忽略无效的阶段名
        
        return [step for step in DEFAULT_STAGE_SEQUENCE if step not in satisfied_steps]
    
    def is_step_completed(self, video_id: str, step: TaskStep) -> bool:
        """检查步骤是否已完成"""
        task = self.get_task(video_id, step)
        return task is not None and task.status == TaskStatus.COMPLETED

    def is_step_satisfied(self, video_id: str, step: TaskStep) -> bool:
        """检查步骤是否已满足（COMPLETED 或 SKIPPED）。"""
        task = self.get_task(video_id, step)
        return task is not None and is_task_status_satisfied(task.status)
    
    def delete_tasks_for_video(self, video_id: str) -> int:
        """
        删除视频的所有任务记录
        
        用于重新创建视频时清理旧任务，避免重复记录。
        
        Args:
            video_id: 视频ID
            
        Returns:
            删除的任务数量
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM tasks WHERE video_id = ?", (video_id,))
            return cursor.rowcount
    
    def invalidate_downstream_tasks(self, video_id: str, from_step: TaskStep) -> int:
        """
        使某阶段之后的所有任务失效（设为待处理）
        
        当强制重新处理某个阶段时，后续阶段即使之前已完成也应该被重置，
        因为它们的输入依赖于被重新处理的阶段。
        
        Args:
            video_id: 视频ID
            from_step: 起始阶段（该阶段之后的所有阶段将被重置）
            
        Returns:
            被重置的任务数量
        """
        # 获取阶段顺序索引
        try:
            from_index = DEFAULT_STAGE_SEQUENCE.index(from_step)
        except ValueError:
            return 0
        
        # 获取需要重置的后续阶段
        downstream_steps = DEFAULT_STAGE_SEQUENCE[from_index + 1:]
        if not downstream_steps:
            return 0
        
        step_values = [s.value for s in downstream_steps]
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # 将后续已满足的任务重置为待处理
            placeholders = ','.join('?' * len(step_values))
            cursor.execute(f"""
                UPDATE tasks 
                SET status = 'pending', started_at = NULL, completed_at = NULL, error_message = NULL
                WHERE video_id = ? AND step IN ({placeholders}) AND status IN ('completed', 'skipped')
            """, [video_id] + step_values)
            
            return cursor.rowcount
    
    def _row_to_task(self, row) -> Task:
        """将数据库行转换为 Task 对象"""
        return Task(
            id=row['id'],
            video_id=row['video_id'],
            step=TaskStep(row['step']),
            status=TaskStatus(row['status']),
            gpu_id=row['gpu_id'],
            started_at=datetime.fromisoformat(row['started_at']) if row['started_at'] else None,
            completed_at=datetime.fromisoformat(row['completed_at']) if row['completed_at'] else None,
            error_message=row['error_message']
        )
    
    def batch_get_video_progress(self, video_ids: Optional[List[str]] = None) -> Dict[str, Dict]:
        """
        批量获取视频的任务进度（消除 N+1 查询）
        
        一次 SQL 查询获取所有视频的已完成阶段数，替代逐个调用
        get_tasks() + get_pending_steps() 的模式。
        
        Args:
            video_ids: 要查询的视频ID列表，None 表示查询全部
            
        Returns:
            {video_id: {"completed": int, "total": 7, "progress": int,
                        "task_status": {step: {"status": str, "error": str|None}}}}
        """
        total_steps = len(DEFAULT_STAGE_SEQUENCE)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            if video_ids:
                placeholders = ','.join('?' * len(video_ids))
                cursor.execute(f"""
                    SELECT video_id, step, status, error_message,
                           ROW_NUMBER() OVER (PARTITION BY video_id, step ORDER BY id DESC) as rn
                    FROM tasks
                    WHERE video_id IN ({placeholders})
                """, video_ids)
            else:
                cursor.execute("""
                    SELECT video_id, step, status, error_message,
                           ROW_NUMBER() OVER (PARTITION BY video_id, step ORDER BY id DESC) as rn
                    FROM tasks
                """)
            
            # 按视频分组，每个 step 只取最新记录 (rn=1)
            video_tasks: Dict[str, Dict[str, Dict]] = {}
            for row in cursor.fetchall():
                if row['rn'] != 1:
                    continue
                vid = row['video_id']
                if vid not in video_tasks:
                    video_tasks[vid] = {}
                video_tasks[vid][row['step']] = {
                    "status": row['status'],
                    "error": row['error_message']
                }
            
            # 构建结果
            result = {}
            target_ids = video_ids if video_ids else list(video_tasks.keys())
            for vid in target_ids:
                tasks = video_tasks.get(vid, {})
                # 构建完整的 task_status（7个阶段）
                task_status = {}
                completed_count = 0
                has_failed = False
                has_running = False
                has_preceding_failure = False
                for step in DEFAULT_STAGE_SEQUENCE:
                    step_val = step.value
                    if step_val in tasks:
                        t = tasks[step_val]
                        task_status[step_val] = t
                        if is_task_status_satisfied(t["status"]):
                            completed_count += 1
                        if t["status"] == "failed":
                            has_failed = True
                            has_preceding_failure = True
                        if t["status"] == "running":
                            has_running = True
                    else:
                        # 前置阶段 failed → 后续未执行的阶段标记为 blocked 而非 pending
                        status = "blocked" if has_preceding_failure else "pending"
                        task_status[step_val] = {"status": status, "error": None}
                
                progress = int(completed_count / total_steps * 100)
                result[vid] = {
                    "completed": completed_count,
                    "total": total_steps,
                    "progress": progress,
                    "task_status": task_status,
                    "has_failed": has_failed,
                    "has_running": has_running,
                }
            
            return result
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息（包含视频级别的状态统计）
        
        Returns:
            dict with keys:
                total_videos: 视频总数
                completed_videos: 所有7步都完成的视频数
                failed_videos: 有任意步骤失败的视频数
                running_videos: 有任意步骤正在运行的视频数
                tasks_by_status: 各步骤状态统计
        """
        total_steps = len(DEFAULT_STAGE_SEQUENCE)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # 视频总数
            cursor.execute("SELECT COUNT(*) as count FROM videos")
            total_videos = cursor.fetchone()['count']
            
            # 视频级别状态统计（基于 tasks 表，每个 video+step 取最新记录）
            # 使用子查询取每个 video_id+step 的最新状态
            cursor.execute(f"""
                WITH latest_tasks AS (
                    SELECT video_id, step, status,
                           ROW_NUMBER() OVER (PARTITION BY video_id, step ORDER BY id DESC) as rn
                    FROM tasks
                ),
                video_stats AS (
                    SELECT 
                        video_id,
                        SUM(CASE WHEN status IN ('completed', 'skipped') THEN 1 ELSE 0 END) as satisfied_count,
                        SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed_count,
                        SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) as running_count
                    FROM latest_tasks
                    WHERE rn = 1
                    GROUP BY video_id
                )
                SELECT 
                    SUM(CASE WHEN satisfied_count >= {total_steps} THEN 1 ELSE 0 END) as completed_videos,
                    SUM(CASE WHEN failed_count > 0 THEN 1 ELSE 0 END) as failed_videos,
                    SUM(CASE WHEN running_count > 0 THEN 1 ELSE 0 END) as running_videos,
                    SUM(CASE WHEN satisfied_count > 0 AND satisfied_count < {total_steps}
                                  AND failed_count = 0 AND running_count = 0
                         THEN 1 ELSE 0 END) as partial_completed_videos
                FROM video_stats vs
                JOIN videos v ON v.id = vs.video_id
                WHERE CAST(COALESCE(JSON_EXTRACT(v.metadata, '$.unavailable'), '0') AS TEXT) NOT IN ('1', 'true')
            """)
            row = cursor.fetchone()
            completed_videos = row['completed_videos'] or 0
            failed_videos = row['failed_videos'] or 0
            running_videos = row['running_videos'] or 0
            partial_completed_videos = row['partial_completed_videos'] or 0
            
            # 各步骤状态统计
            cursor.execute("""
                SELECT step, status, COUNT(*) as count 
                FROM tasks 
                GROUP BY step, status
            """)
            
            stats = {
                'total_videos': total_videos,
                'completed_videos': completed_videos,
                'failed_videos': failed_videos,
                'running_videos': running_videos,
                'partial_completed_videos': partial_completed_videos,
                'tasks_by_status': {}
            }
            
            for row in cursor.fetchall():
                step = row['step']
                status = row['status']
                count = row['count']
                
                if step not in stats['tasks_by_status']:
                    stats['tasks_by_status'][step] = {}
                
                stats['tasks_by_status'][step][status] = count
            
            return stats
    
    # ==================== Playlist 相关方法 ====================
    
    def add_playlist(self, playlist: Playlist) -> None:
        """添加 Playlist 记录"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO playlists 
                (id, title, source_url, channel, channel_id, video_count, 
                 last_synced_at, created_at, updated_at, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title, source_url = excluded.source_url,
                    channel = excluded.channel, channel_id = excluded.channel_id,
                    video_count = excluded.video_count, last_synced_at = excluded.last_synced_at,
                    created_at = excluded.created_at, updated_at = excluded.updated_at,
                    metadata = excluded.metadata
            """, (
                playlist.id,
                playlist.title,
                playlist.source_url,
                playlist.channel,
                playlist.channel_id,
                playlist.video_count,
                playlist.last_synced_at,
                playlist.created_at,
                playlist.updated_at,
                json.dumps(playlist.metadata, ensure_ascii=False)
            ))
    
    def get_playlist(self, playlist_id: str) -> Optional[Playlist]:
        """获取 Playlist 记录"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM playlists WHERE id = ?", (playlist_id,))
            row = cursor.fetchone()
            
            if row:
                return self._row_to_playlist(row)
            return None
    
    def list_playlists(self) -> List[Playlist]:
        """列出所有 Playlist"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM playlists ORDER BY updated_at DESC")
            return [self._row_to_playlist(row) for row in cursor.fetchall()]
    
    def update_playlist(self, playlist_id: str, **kwargs) -> None:
        """更新 Playlist 记录"""
        allowed_fields = {'title', 'video_count', 'last_synced_at', 'metadata'}
        updates = {k: v for k, v in kwargs.items() if k in allowed_fields}
        
        if not updates:
            return
        
        updates['updated_at'] = datetime.now()
        
        if 'metadata' in updates:
            updates['metadata'] = json.dumps(updates['metadata'], ensure_ascii=False)
        
        set_clause = ', '.join(f"{k} = ?" for k in updates.keys())
        values = list(updates.values()) + [playlist_id]
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"UPDATE playlists SET {set_clause} WHERE id = ?", values)
    
    def delete_playlist(self, playlist_id: str) -> None:
        """删除 Playlist（不删除关联的视频）"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # 删除关联表记录
            cursor.execute("DELETE FROM playlist_videos WHERE playlist_id = ?", (playlist_id,))
            # 清除视频的 playlist 关联（向后兼容）
            cursor.execute("""
                UPDATE videos SET playlist_id = NULL, playlist_index = NULL 
                WHERE playlist_id = ?
            """, (playlist_id,))
            # 删除 playlist
            cursor.execute("DELETE FROM playlists WHERE id = ?", (playlist_id,))
    
    def delete_video(self, video_id: str) -> None:
        """删除视频及其相关任务记录"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # 删除关联表记录（多对多）
            cursor.execute("DELETE FROM playlist_videos WHERE video_id = ?", (video_id,))
            # 删除相关的任务记录
            cursor.execute("DELETE FROM tasks WHERE video_id = ?", (video_id,))
            # 删除视频记录
            cursor.execute("DELETE FROM videos WHERE id = ?", (video_id,))
    
    def get_playlist_video_ids(self, playlist_id: str) -> Set[str]:
        """获取 Playlist 下所有视频的 ID 集合（用于增量同步）"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # 优先从关联表查询（多对多）
            cursor.execute(
                "SELECT video_id FROM playlist_videos WHERE playlist_id = ?", 
                (playlist_id,)
            )
            result = {row['video_id'] for row in cursor.fetchall()}
            if result:
                return result
            # 向后兼容：从 videos 表查询
            cursor.execute(
                "SELECT id FROM videos WHERE playlist_id = ?", 
                (playlist_id,)
            )
            return {row['id'] for row in cursor.fetchall()}
    
    def add_video_to_playlist(
        self,
        video_id: str,
        playlist_id: str,
        playlist_index: int = 0,
        upload_order_index: int = 0
    ) -> None:
        """添加视频到 Playlist（多对多关联）"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO playlist_videos 
                (playlist_id, video_id, playlist_index, upload_order_index, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(playlist_id, video_id) DO UPDATE SET
                    playlist_index = excluded.playlist_index,
                    upload_order_index = excluded.upload_order_index,
                    created_at = excluded.created_at
            """, (playlist_id, video_id, playlist_index, upload_order_index, datetime.now()))
            # 同时更新 video 表的 playlist_id（向后兼容，保留第一个关联）
            cursor.execute("""
                UPDATE videos SET playlist_id = ?, playlist_index = ?, updated_at = ?
                WHERE id = ? AND (playlist_id IS NULL OR playlist_id = ?)
            """, (playlist_id, playlist_index, datetime.now(), video_id, playlist_id))

    def remove_video_from_playlist(self, video_id: str, playlist_id: str) -> None:
        """移除视频与指定 Playlist 的关联
        
        仅删除关联表中的一条记录，不删除视频本身。
        同时维护 videos 表中的向后兼容字段 playlist_id / playlist_index：
        - 若当前 legacy 指针不是被移除的 playlist，则无需改动
        - 若当前 legacy 指针正好指向被移除的 playlist，则切到剩余任一关联
          （按创建顺序取第一条），若无剩余关联则清空
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "DELETE FROM playlist_videos WHERE playlist_id = ? AND video_id = ?",
                (playlist_id, video_id),
            )

            cursor.execute(
                "SELECT playlist_id FROM videos WHERE id = ?",
                (video_id,),
            )
            video_row = cursor.fetchone()
            if not video_row or video_row["playlist_id"] != playlist_id:
                return

            cursor.execute("""
                SELECT playlist_id, playlist_index
                FROM playlist_videos
                WHERE video_id = ?
                ORDER BY created_at ASC, playlist_id ASC
                LIMIT 1
            """, (video_id,))
            next_row = cursor.fetchone()

            if next_row:
                cursor.execute("""
                    UPDATE videos
                    SET playlist_id = ?, playlist_index = ?, updated_at = ?
                    WHERE id = ?
                """, (
                    next_row["playlist_id"],
                    next_row["playlist_index"],
                    datetime.now(),
                    video_id,
                ))
            else:
                cursor.execute("""
                    UPDATE videos
                    SET playlist_id = NULL, playlist_index = NULL, updated_at = ?
                    WHERE id = ?
                """, (datetime.now(), video_id))
    
    def update_video_playlist_info(
        self,
        video_id: str,
        playlist_id: str,
        playlist_index: int
    ) -> None:
        """更新视频的 Playlist 关联信息（保留 upload_order_index）"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # 使用 ON CONFLICT UPDATE 而非 INSERT OR REPLACE
            # INSERT OR REPLACE 会删除旧行再插入，丢失 upload_order_index
            cursor.execute("""
                INSERT INTO playlist_videos 
                (playlist_id, video_id, playlist_index, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(playlist_id, video_id) DO UPDATE SET
                    playlist_index = excluded.playlist_index
            """, (playlist_id, video_id, playlist_index, datetime.now()))
            # 向后兼容：更新 videos 表（仅当该视频未关联其他 playlist 时）
            cursor.execute("""
                UPDATE videos 
                SET playlist_id = ?, playlist_index = ?, updated_at = ?
                WHERE id = ? AND (playlist_id IS NULL OR playlist_id = ?)
            """, (playlist_id, playlist_index, datetime.now(), video_id, playlist_id))

    def update_videos_playlist_info_batch(
        self,
        playlist_id: str,
        updates: List[tuple[str, int]],
    ) -> None:
        """批量更新同一 Playlist 的成员索引，并只提交一次事务。

        Watch 同步通常需要更新数千个已有成员。逐条调用
        ``update_video_playlist_info`` 会为每个成员创建连接并提交一次
        SQLite 事务，在 NFS 上会把一次无变化的同步放大成数分钟的写锁。
        空更新保持 no-op，重复 video_id 时采用最后一次索引。
        """
        if not updates:
            return
        latest = {video_id: playlist_index for video_id, playlist_index in updates}
        now = datetime.now()

        def _do_update():
            with self.get_connection() as conn:
                conn.executemany(
                    """INSERT INTO playlist_videos
                       (playlist_id, video_id, playlist_index, created_at)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(playlist_id, video_id) DO UPDATE SET
                           playlist_index = excluded.playlist_index""",
                    [(playlist_id, video_id, index, now) for video_id, index in latest.items()],
                )
                conn.executemany(
                    """UPDATE videos
                       SET playlist_id = ?, playlist_index = ?, updated_at = ?
                       WHERE id = ? AND (playlist_id IS NULL OR playlist_id = ?)""",
                    [(playlist_id, index, now, video_id, playlist_id)
                     for video_id, index in latest.items()],
                )

        self._retry_on_locked(_do_update)
    
    def get_video_playlists(self, video_id: str) -> List[str]:
        """获取视频所属的所有 Playlist ID 列表"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT playlist_id FROM playlist_videos WHERE video_id = ?",
                (video_id,)
            )
            return [row['playlist_id'] for row in cursor.fetchall()]
    
    def get_playlist_video_info(self, playlist_id: str, video_id: str) -> Optional[Dict[str, Any]]:
        """获取视频在指定 Playlist 中的关联信息"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT playlist_index, upload_order_index, created_at 
                FROM playlist_videos 
                WHERE playlist_id = ? AND video_id = ?
            """, (playlist_id, video_id))
            row = cursor.fetchone()
            if row:
                return {
                    'playlist_index': row['playlist_index'],
                    'upload_order_index': row['upload_order_index'],
                    'created_at': row['created_at']
                }
            return None
    
    def update_playlist_video_order_index(
        self,
        playlist_id: str,
        video_id: str,
        upload_order_index: int
    ) -> None:
        """更新视频在 Playlist 中的时间顺序索引"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE playlist_videos 
                SET upload_order_index = ?
                WHERE playlist_id = ? AND video_id = ?
            """, (upload_order_index, playlist_id, video_id))
    
    def batch_get_playlist_progress(self) -> Dict[str, Dict[str, Any]]:
        """批量获取所有 playlist 的进度统计（单次 SQL，替代逐视频 N+1 查询）
        
        Returns:
            {playlist_id: {'total': N, 'completed': N, 'failed': N, 'unavailable': N, 'pending': N}}
        """
        total_steps = len(DEFAULT_STAGE_SEQUENCE)
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute(f"""
                WITH latest_tasks AS (
                    SELECT video_id, step, status,
                           ROW_NUMBER() OVER (PARTITION BY video_id, step ORDER BY id DESC) as rn
                    FROM tasks
                ),
                video_task_summary AS (
                    SELECT 
                        video_id,
                        SUM(CASE WHEN status IN ('completed', 'skipped') THEN 1 ELSE 0 END) as satisfied_steps,
                        SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed_steps
                    FROM latest_tasks
                    WHERE rn = 1
                    GROUP BY video_id
                )
                SELECT 
                    pv.playlist_id,
                    COUNT(*) as total,
                    SUM(CASE WHEN CAST(JSON_EXTRACT(v.metadata, '$.unavailable') AS TEXT) IN ('1', 'true') THEN 1 ELSE 0 END) as unavailable,
                    SUM(CASE WHEN CAST(COALESCE(JSON_EXTRACT(v.metadata, '$.unavailable'), '0') AS TEXT) NOT IN ('1', 'true')
                                  AND COALESCE(vts.satisfied_steps, 0) >= {total_steps} THEN 1 ELSE 0 END) as completed,
                    SUM(CASE WHEN CAST(COALESCE(JSON_EXTRACT(v.metadata, '$.unavailable'), '0') AS TEXT) NOT IN ('1', 'true')
                                  AND COALESCE(vts.failed_steps, 0) > 0 THEN 1 ELSE 0 END) as failed,
                    SUM(CASE WHEN CAST(COALESCE(JSON_EXTRACT(v.metadata, '$.unavailable'), '0') AS TEXT) NOT IN ('1', 'true')
                                  AND COALESCE(vts.satisfied_steps, 0) > 0
                                  AND COALESCE(vts.satisfied_steps, 0) < {total_steps}
                                  AND COALESCE(vts.failed_steps, 0) = 0
                         THEN 1 ELSE 0 END) as partial_completed
                FROM playlist_videos pv
                JOIN videos v ON v.id = pv.video_id
                LEFT JOIN video_task_summary vts ON vts.video_id = pv.video_id
                GROUP BY pv.playlist_id
            """)
            
            result = {}
            for row in cursor.fetchall():
                pid = row['playlist_id']
                total = row['total'] or 0
                unavailable = row['unavailable'] or 0
                completed = row['completed'] or 0
                failed = row['failed'] or 0
                partial_completed = row['partial_completed'] or 0
                processable = total - unavailable
                result[pid] = {
                    'total': total,
                    'completed': completed,
                    'partial_completed': partial_completed,
                    'failed': failed,
                    'unavailable': unavailable,
                    'pending': processable - completed - partial_completed - failed,
                }
            return result
    
    def _row_to_playlist(self, row) -> Playlist:
        """将数据库行转换为 Playlist 对象"""
        return Playlist(
            id=row['id'],
            title=row['title'],
            source_url=row['source_url'],
            channel=row['channel'],
            channel_id=row['channel_id'],
            video_count=row['video_count'] or 0,
            last_synced_at=datetime.fromisoformat(row['last_synced_at']) if row['last_synced_at'] else None,
            created_at=datetime.fromisoformat(row['created_at']),
            updated_at=datetime.fromisoformat(row['updated_at']),
            metadata=json.loads(row['metadata']) if row['metadata'] else {}
        )
