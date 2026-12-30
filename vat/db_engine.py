"""数据库连接的唯一入口。

`storage.database_path` 填文件路径时使用 SQLite，填 `postgresql://...` 时使用 PostgreSQL。
调用方写同一套 SQL，不需要知道后面是哪一种：

- SQLite：直接返回标准库 `sqlite3` 的连接，适合一台机器使用；
- PostgreSQL：官方驱动 `psycopg` 及其连接池，适合几台机器共用。可靠性、并发和一致性由
  PostgreSQL 保证，这里只做占位符和少量 SQL 方言的转换。

几台机器共用时，每个运行中的 VAT 进程每 30 秒在 `processes` 表报告一次，
其他机器据此判断它是在运行还是已经中断。第一台机器的时区记在库里，之后连接的机器自动采用，
所以容器（通常是 UTC）和主机写下的时间可以直接比较。
"""
import atexit
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from .utils import process
from .utils.logger import setup_logger

logger = setup_logger("db_engine")

_BUSY_TIMEOUT_S = 120
_HEARTBEAT_INTERVAL_S = 30
_HEARTBEAT_TIMEOUT_S = 90
# 所有写事务共用的锁编号：同一时刻只有一个写入者，与 SQLite 的行为一致
_WRITE_LOCK_ID = 0x564154


def _server_errors():
    try:
        import psycopg
    except ImportError:
        return (), ()
    return (psycopg.IntegrityError,), (psycopg.OperationalError,)


_integrity, _operational = _server_errors()
IntegrityError = (sqlite3.IntegrityError, *_integrity)
OperationalError = (sqlite3.OperationalError, *_operational)


def is_server(database) -> bool:
    return str(database).startswith(("postgresql://", "postgres://"))


def describe(database) -> str:
    """用于日志和界面显示，不含密码。"""
    if not is_server(database):
        return str(database)
    parts = urlsplit(str(database))
    return f"postgresql://{parts.hostname}{parts.path}"


def connect(database, *, timeout: float = _BUSY_TIMEOUT_S, read_only: bool = False):
    """打开一个连接，用完必须 close()。"""
    if is_server(database):
        return _ServerConnection(_pool(str(database)), read_only, timeout)
    if read_only:
        conn = sqlite3.connect(f"{Path(database).absolute().as_uri()}?mode=ro", uri=True, timeout=timeout)
    else:
        conn = sqlite3.connect(str(database), timeout=timeout)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
    return conn


def copy_database(source, target) -> None:
    """用 SQLite 的在线备份接口复制，期间其他进程可以继续读写；复制后检查副本完整。"""
    with _closing(connect(source, read_only=True)) as original, _closing(sqlite3.connect(str(target))) as copy:
        original.backup(copy)
        copy.execute("PRAGMA journal_mode=DELETE")  # 副本只有一个文件
        if copy.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("数据库副本没有通过完整性检查")


def is_damaged(database) -> bool:
    """SQLite 文件是否已损坏。文件不存在或暂时被占用都不算。"""
    if not Path(database).exists():
        return False
    try:
        with _closing(connect(database, timeout=10)) as conn:
            return conn.execute("PRAGMA quick_check").fetchone()[0] != "ok"
    except sqlite3.OperationalError:
        return False
    except sqlite3.DatabaseError:
        return True


def enable_wal(conn) -> None:
    """SQLite 读写互不阻塞的模式，设置一次即长期有效。"""
    if isinstance(conn, sqlite3.Connection):
        conn.execute("PRAGMA journal_mode=WAL")


def table_names(conn) -> List[str]:
    if isinstance(conn, sqlite3.Connection):
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    else:
        rows = conn.execute(
            "SELECT table_name AS name FROM information_schema.tables "
            "WHERE table_schema = current_schema() ORDER BY table_name")
    return [row["name"] for row in rows.fetchall()]


def table_columns(conn, table: str) -> List[Dict]:
    """列信息：name、type、notnull、pk、default。"""
    if isinstance(conn, sqlite3.Connection):
        return [
            {"name": row["name"], "type": row["type"], "notnull": bool(row["notnull"]),
             "pk": bool(row["pk"]), "default": row["dflt_value"]}
            for row in conn.execute(f'PRAGMA table_info("{table}")').fetchall()
        ]
    keys = {row["name"] for row in conn.execute(
        """SELECT k.column_name AS name FROM information_schema.table_constraints c
           JOIN information_schema.key_column_usage k
             ON k.constraint_name = c.constraint_name AND k.table_schema = c.table_schema
           WHERE c.constraint_type = 'PRIMARY KEY' AND c.table_name = ?
             AND c.table_schema = current_schema()""", (table,)).fetchall()}
    return [
        {"name": row["name"], "type": row["type"].upper(), "notnull": row["nullable"] == "NO",
         "pk": row["name"] in keys, "default": row["default_value"]}
        for row in conn.execute(
            """SELECT column_name AS name, data_type AS type, is_nullable AS nullable,
                      column_default AS default_value
               FROM information_schema.columns
               WHERE table_name = ? AND table_schema = current_schema()
               ORDER BY ordinal_position""", (table,)).fetchall()
    ]


# ==================== 进程归属 ====================

def owner_marker(database, pid: int) -> str:
    """标识某个进程，进程号被系统重复使用时能区分。几台机器共用数据库时包含机器标识。"""
    identity = process.identity(pid)
    return f"{process.host_id()}|{identity}" if is_server(database) else identity


def owned_elsewhere(marker) -> bool:
    """记录是否属于另一台机器上的进程。"""
    host = str(marker or "").rpartition("|")[0]
    return bool(host) and host != process.host_id()


def now(conn) -> datetime:
    """当前时间。几台机器共用数据库时取数据库服务器的，不受各机器时钟影响。"""
    if isinstance(conn, sqlite3.Connection):
        return datetime.now()
    row = conn.execute("SELECT extract(epoch FROM clock_timestamp()) AS t").fetchone()
    return datetime.fromtimestamp(float(row["t"]))


def remote_owner_alive(database, marker: str, pid: int) -> bool:
    """另一台机器上的进程最近是否报告过。"""
    host, _, identity = marker.rpartition("|")
    with _closing(connect(database)) as conn:
        return conn.execute(
            f"""SELECT 1 FROM processes WHERE host = ? AND pid = ? AND identity = ?
                AND heartbeat_at > now() - interval '{_HEARTBEAT_TIMEOUT_S} seconds'""",
            (host, pid, identity)).fetchone() is not None


def stop_remote_owner(database, marker: str, pid: int) -> bool:
    """请求另一台机器上的进程停止，它在下次报告时收到。进程已不在时返回 False。"""
    host, _, identity = marker.rpartition("|")
    with _closing(connect(database)) as conn:
        stopped = conn.execute("UPDATE processes SET stop_requested = 1 WHERE host = ? AND pid = ? AND identity = ?",
                               (host, pid, identity)).rowcount
        conn.commit()
        return stopped > 0


def report_child(database, pid: int) -> None:
    """替刚启动的子进程先报告一次，它自己开始报告前不会被误判为中断。"""
    if is_server(database):
        _report(database, pid)


def ensure_heartbeat(database) -> None:
    """几台机器共用数据库时，让本进程开始定时报告。重复调用无影响。"""
    if not is_server(database):
        return
    key = (os.getpid(), str(database))
    with _heartbeat_lock:
        if key in _heartbeats:
            return
        _heartbeats.add(key)
    _report(database, os.getpid())
    _warn_clock_skew(database)
    threading.Thread(target=_heartbeat_loop, args=(str(database),), daemon=True,
                     name="vat-heartbeat").start()
    atexit.register(_forget, str(database), os.getpid())


_heartbeats: set = set()
_heartbeat_lock = threading.Lock()


def _create_processes_table(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS processes (
            host TEXT NOT NULL,
            pid INTEGER NOT NULL,
            identity TEXT NOT NULL,
            heartbeat_at TIMESTAMPTZ NOT NULL,
            stop_requested INTEGER DEFAULT 0,
            PRIMARY KEY (host, pid)
        )""")


def _report(database, pid: int) -> bool:
    """更新在线时间，返回是否有人请求停止。时间一律用数据库服务器的，不受各机器时钟影响。"""
    with _closing(connect(database)) as conn:
        row = conn.execute(
            """INSERT INTO processes (host, pid, identity, heartbeat_at) VALUES (?, ?, ?, now())
               ON CONFLICT(host, pid) DO UPDATE SET heartbeat_at = now(), identity = excluded.identity,
                   stop_requested = CASE WHEN processes.identity = excluded.identity
                                         THEN processes.stop_requested ELSE 0 END
               RETURNING stop_requested""", (process.host_id(), pid, process.identity(pid))).fetchone()
        conn.execute("DELETE FROM processes WHERE heartbeat_at < now() - interval '1 day'")
        conn.commit()
        return bool(row["stop_requested"])


def _forget(database, pid: int) -> None:
    if pid != os.getpid():
        return
    try:
        with _closing(connect(database, timeout=5)) as conn:
            conn.execute("DELETE FROM processes WHERE host = ? AND pid = ?", (process.host_id(), pid))
            conn.commit()
    except Exception:
        pass


def _heartbeat_loop(database: str) -> None:
    pause, key = threading.Event(), (os.getpid(), database)
    while not pause.wait(_HEARTBEAT_INTERVAL_S) and key in _heartbeats:
        try:
            if _report(database, os.getpid()):
                logger.info("收到其他机器发来的停止请求")
                process.terminate_self()
                return
        except Exception as exc:
            logger.warning(f"暂时无法报告运行状态: {exc}")


def _warn_clock_skew(database) -> None:
    with _closing(connect(database)) as conn:
        server = float(conn.execute("SELECT extract(epoch FROM clock_timestamp()) AS t").fetchone()["t"])
    skew = abs(server - datetime.now().timestamp())
    if skew > 30:
        logger.warning(f"本机时间与数据库服务器相差 {skew:.0f} 秒，请开启系统自动对时")


def _posix_timezone(offset: timedelta) -> str:
    """固定时差的写法，不依赖系统里的时区资料，例如东八区是 <+0800>-8:00。"""
    minutes = round(offset.total_seconds() / 60)
    sign, (hours, rest) = "+" if minutes >= 0 else "-", divmod(abs(minutes), 60)
    return f"<{sign}{hours:02d}{rest:02d}>{'-' if minutes >= 0 else ''}{hours}:{rest:02d}"


def _known_timezone(name: str) -> bool:
    try:
        ZoneInfo(name)
        return True
    except (ValueError, OSError, KeyError):
        return False


def _local_timezone() -> str:
    name = os.environ.get("TZ") or os.path.realpath("/etc/localtime").partition("zoneinfo/")[2]
    return name if name and _known_timezone(name) else _posix_timezone(datetime.now().astimezone().utcoffset())


def _share_timezone(conn) -> None:
    """让本进程与数据库里记录的时区一致；还没有记录时，记下本机的。"""
    if not hasattr(time, "tzset"):
        return
    conn.execute("CREATE TABLE IF NOT EXISTS shared_settings (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("INSERT INTO shared_settings (name, value) VALUES ('timezone', ?) ON CONFLICT (name) DO NOTHING",
                 (_local_timezone(),))
    name = conn.execute("SELECT value FROM shared_settings WHERE name = 'timezone'").fetchone()["value"]
    before = datetime.now().astimezone().utcoffset()
    if not name.startswith("<") and not _known_timezone(name):  # 精简的容器里可能没有时区资料
        seconds = conn.execute("SELECT extract(epoch FROM (now() AT TIME ZONE ?) - (now() AT TIME ZONE 'UTC')) AS s",
                               (name,)).fetchone()["s"]
        name = _posix_timezone(timedelta(seconds=float(seconds)))
    os.environ["TZ"] = name  # 之后启动的子进程也一致
    time.tzset()
    after = datetime.now().astimezone().utcoffset()
    if after != before:
        logger.info(f"时区改为与共用数据库一致: UTC{after.total_seconds() / 3600:+g} 小时")


class _closing:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self.conn

    def __exit__(self, exc_type, *_):
        if exc_type:
            self.conn.rollback()
        self.conn.close()


# ==================== PostgreSQL ====================

_pools: Dict = {}
_pools_lock = threading.Lock()


def _pool(url: str):
    """每个进程一个连接池；断线后由连接池重新连接。"""
    key = (os.getpid(), url)
    with _pools_lock:
        if key not in _pools:
            try:
                from psycopg_pool import ConnectionPool
            except ImportError as exc:
                raise RuntimeError(
                    "几台机器共用的数据库需要安装 psycopg：pip install 'psycopg[binary,pool]'") from exc
            pool = ConnectionPool(
                url, min_size=0, max_size=32, timeout=_BUSY_TIMEOUT_S, open=True,
                check=ConnectionPool.check_connection,
                kwargs={
                    "row_factory": _row_factory, "connect_timeout": 10,
                    "keepalives_idle": 30, "keepalives_interval": 10, "keepalives_count": 3,
                    # 机器突然断电时，服务器 2 分钟内放开它占着的写锁
                    "options": f"-c lock_timeout={_BUSY_TIMEOUT_S}s "
                               "-c idle_in_transaction_session_timeout=120s "
                               "-c tcp_keepalives_idle=30 -c tcp_keepalives_interval=10 "
                               "-c tcp_keepalives_count=3",
                },
            )
            _pools[key] = pool
            atexit.register(_close_pool, key)
        return _pools[key]


def _close_pool(key) -> None:
    if key[0] == os.getpid() and key in _pools:
        _pools.pop(key).close(timeout=2)


class Row:
    """与 sqlite3.Row 用法相同：可按列名或序号取值，逐个遍历得到值。"""
    __slots__ = ("_index", "_values")

    def __init__(self, index, values):
        self._index, self._values = index, values

    def __getitem__(self, key):
        if isinstance(key, (int, slice)):
            return self._values[key]
        try:
            return self._values[self._index[key]]
        except KeyError:
            raise IndexError(f"No item with that key: {key}") from None

    def keys(self):
        return list(self._index)

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __eq__(self, other):
        return tuple(self._values) == tuple(other)

    def __repr__(self):
        return f"Row({dict(zip(self._index, self._values))})"


def _row_factory(cursor):
    index = {column.name: i for i, column in enumerate(cursor.description or ())}
    return lambda values: Row(index, values)


_WRITE = re.compile(r"\s*(INSERT|UPDATE|DELETE|CREATE|ALTER|DROP)\b", re.I)
_TYPES = [
    (r"INTEGER\s+PRIMARY\s+KEY\s+AUTOINCREMENT", "BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY"),
    (r"\bTIMESTAMP\s+DEFAULT\s+CURRENT_TIMESTAMP", "TEXT DEFAULT to_char(now(), 'YYYY-MM-DD HH24:MI:SS')"),
    (r"\bTIMESTAMP\b", "TEXT"),
    (r"\bINTEGER\b", "BIGINT"),
    (r"\bREAL\b", "DOUBLE PRECISION"),
    # SQLite 默认不检查外键，两边保持一致
    (r",\s*FOREIGN\s+KEY\s*\([^)]*\)\s*REFERENCES\s+\w+\s*\([^)]*\)", ""),
    (r"\bADD\s+COLUMN\s+(?!IF\b)", "ADD COLUMN IF NOT EXISTS "),
]


@lru_cache(maxsize=2048)
def _translate(sql: str) -> str:
    """把本项目使用的 SQLite 写法转成 PostgreSQL 写法。"""
    if re.match(r"\s*(CREATE|ALTER)\s+TABLE", sql, re.I):
        for pattern, replacement in _TYPES:
            sql = re.sub(pattern, replacement, sql, flags=re.I)
    sql = re.sub(r"\bLIKE\b", "ILIKE", sql)
    return sql.replace("%", "%%").replace("?", "%s")


def _parameter(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, datetime):
        return value.isoformat(" ")
    return value


class _ServerCursor:
    def __init__(self, conn: "_ServerConnection"):
        self._conn = conn
        self._cursor = conn._raw.cursor()

    def execute(self, sql, params=()):
        if sql.strip().upper().startswith("BEGIN"):
            self._conn._lock_for_writing()
            return self
        if _WRITE.match(sql):
            self._conn._lock_for_writing()
        self._cursor.execute(_translate(sql), [_parameter(p) for p in params])
        return self

    def executemany(self, sql, rows):
        self._conn._lock_for_writing()
        self._cursor.executemany(_translate(sql), [[_parameter(p) for p in row] for row in rows])
        return self

    def fetchone(self):
        return self._cursor.fetchone()

    def fetchall(self):
        return self._cursor.fetchall()

    def __iter__(self):
        return iter(self._cursor)

    @property
    def rowcount(self):
        return self._cursor.rowcount

    @property
    def lastrowid(self):
        return self._conn._raw.execute("SELECT lastval() AS id").fetchone()["id"]


class _ServerConnection:
    """用法与 sqlite3.Connection 相同的 PostgreSQL 连接。"""

    def __init__(self, pool, read_only: bool, timeout: float):
        self._pool = pool
        self._raw = pool.getconn(timeout)
        self._locked = False
        self._raw.read_only = read_only

    def _lock_for_writing(self):
        if not self._locked:
            self._raw.execute("SELECT pg_advisory_xact_lock(%s)", (_WRITE_LOCK_ID,))
            self._locked = True

    def cursor(self):
        return _ServerCursor(self)

    def execute(self, sql, params=()):
        return self.cursor().execute(sql, params)

    def executemany(self, sql, rows):
        return self.cursor().executemany(sql, rows)

    def commit(self):
        self._raw.commit()
        self._locked = False

    def rollback(self):
        self._raw.rollback()
        self._locked = False

    def close(self):
        if self._raw is not None:
            raw, self._raw = self._raw, None
            try:
                if not raw.closed:
                    raw.rollback()
                    raw.read_only = None
            except Exception as exc:  # 连接已断开。放回去后连接池会自动换一条新的
                logger.debug(f"关闭连接时出错: {exc}")
                raw.close()
            finally:
                self._pool.putconn(raw)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.rollback() if exc_type else self.commit()


_SERVER_SETUP = """
    CREATE OR REPLACE FUNCTION json_extract(doc text, path text) RETURNS text
    LANGUAGE sql IMMUTABLE PARALLEL SAFE AS
    $$ SELECT NULLIF(doc, '')::jsonb #>> string_to_array(substr(path, 3), '.') $$
"""


def prepare_database(conn) -> None:
    """建表前的一次性准备。"""
    if isinstance(conn, sqlite3.Connection):
        enable_wal(conn)
    else:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(_SERVER_SETUP)
        _create_processes_table(conn)
        _share_timezone(conn)
