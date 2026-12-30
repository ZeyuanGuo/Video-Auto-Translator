#!/usr/bin/env python3
"""把现有的 SQLite 数据库搬到 PostgreSQL，供几台机器共用。

用法（先停掉所有 VAT 进程）:
    python scripts/move_database.py data/database.db postgresql://用户:密码@主机/数据库名

原文件全程只读。逐行核对全部一致后才提交，中途出错时目标数据库保持原样。
完成后把配置里的 storage.database_path 改成同一个地址即可；改回原路径就能退回。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vat import db_engine
from vat.database import Database
from vat.utils import process
from vat.utils.resource_lock import ResourceLock
from vat.web.jobs import JobManager

# 只反映当前运行状态、不需要搬的表
_SKIP = {"db_version", "resource_locks", "processes", "sqlite_sequence", "sqlite_stat1"}
_BATCH = 500


def _running_processes(source) -> list:
    tables, found = db_engine.table_names(source), []
    for table in ("web_jobs", "watch_sessions"):
        if table in tables:
            rows = source.execute(f"SELECT pid FROM {table} WHERE status = 'running'").fetchall()
            found += [row["pid"] for row in rows if process.is_alive(row["pid"] or 0)]
    return found


def move(source_path: str, target_url: str, report=print) -> dict:
    """搬运全部数据，返回每个表的行数。"""
    if not Path(source_path).is_file():
        raise SystemExit(f"找不到原数据库: {source_path}")
    source = db_engine.connect(source_path, read_only=True)
    source.execute("BEGIN")
    if running := _running_processes(source):
        raise SystemExit(f"还有 VAT 任务在运行（进程 {running}），请先停止再搬。")

    Database(target_url)
    ResourceLock(target_url, "move")
    JobManager.create_tables(target_url)
    target = db_engine.connect(target_url)
    counts = {}
    try:
        target.execute("BEGIN IMMEDIATE")
        if target.execute("SELECT 1 FROM videos LIMIT 1").fetchone():
            raise SystemExit("目标数据库里已经有视频，为避免混在一起，没有做任何改动。")
        for table in db_engine.table_names(source):
            if table in _SKIP:
                continue
            columns = [column["name"] for column in db_engine.table_columns(source, table)]
            available = {column["name"]: column["type"] for column in db_engine.table_columns(target, table)}
            if missing := set(columns) - set(available):
                raise SystemExit(f"目标表 {table} 缺少列 {sorted(missing)}，没有做任何改动。")
            names = ", ".join(f'"{column}"' for column in columns)
            marks = ", ".join("?" for _ in columns)
            is_text = [available[column] == "TEXT" for column in columns]
            # SQLite 会把时间列里的纯数字文本存成整数，按目标列的类型还原
            rows = [tuple(str(value) if text and isinstance(value, int) else value
                          for value, text in zip(row, is_text))
                    for row in source.execute(f'SELECT {names} FROM "{table}"').fetchall()]
            for start in range(0, len(rows), _BATCH):
                target.executemany(f'INSERT INTO "{table}" ({names}) VALUES ({marks})',
                                   rows[start:start + _BATCH])
            copied = [tuple(row) for row in target.execute(f'SELECT {names} FROM "{table}"').fetchall()]
            if sorted(map(repr, rows)) != sorted(map(repr, copied)):
                raise SystemExit(f"表 {table} 核对不一致，没有做任何改动。")
            if "id" in columns and table in ("tasks", "watch_rounds"):
                target.execute(f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), "
                               f"(SELECT COALESCE(MAX(id), 1) FROM {table}))")
            counts[table] = len(rows)
            report(f"  {table}: {len(rows)} 行，核对一致")
        target.commit()
    except BaseException:
        target.rollback()
        raise
    finally:
        target.close()
        source.close()
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="现有的 SQLite 数据库文件")
    parser.add_argument("target", help="PostgreSQL 地址")
    arguments = parser.parse_args()
    if not db_engine.is_server(arguments.target):
        parser.error("目标地址应以 postgresql:// 开头")
    print(f"从 {arguments.source} 搬到 {db_engine.describe(arguments.target)}")
    move(arguments.source, arguments.target)
    print("完成。把配置里的 storage.database_path 改成这个地址即可生效。")
