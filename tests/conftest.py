"""公共测试设置。

VAT_TEST_POSTGRES_URL：可用的 PostgreSQL 地址，设置后会运行多机共用数据库的专项测试。
VAT_TEST_ALL_ON_POSTGRES=1：所有使用数据库的测试改在 PostgreSQL 上运行，
测试里的每个数据库文件路径对应一个独立的 schema，测试代码不需要任何改动。
"""
import hashlib
import os
import re

import pytest

_POSTGRES_URL = os.environ.get("VAT_TEST_POSTGRES_URL", "") if os.environ.get("VAT_TEST_ALL_ON_POSTGRES") else ""


@pytest.fixture(scope="session", autouse=_POSTGRES_URL != "")
def _run_on_postgres():
    import sqlite3

    from vat import db_engine

    real_connect, real_sqlite_connect = db_engine.connect, sqlite3.connect
    schemas = set()
    tables = "(SELECT tablename AS name, 'table' AS type FROM pg_tables WHERE schemaname = current_schema())"

    class TestCursor(db_engine._ServerCursor):
        """让测试代码自己写的 SQLite 查询也能执行；产品代码不允许依赖这里。"""

        def execute(self, sql, params=()):
            if sql.startswith("PRAGMA table_info"):
                name = re.search(r"\((.+?)\)", sql).group(1)
                return super().execute(
                    "SELECT ordinal_position AS cid, column_name AS name FROM information_schema.columns "
                    "WHERE table_schema = current_schema() AND table_name = ? ORDER BY 1", (name,))
            if sql.startswith("PRAGMA"):
                return super().execute("SELECT 1")
            return super().execute(sql.replace("sqlite_master", f"{tables} AS sqlite_master"), params)

    def connect(database, *, timeout=120, read_only=False):
        if db_engine.is_server(database) or str(database) == ":memory:":
            return real_connect(database, timeout=timeout, read_only=read_only)
        schema = "t" + hashlib.md5(os.path.abspath(str(database)).encode()).hexdigest()[:20]
        conn = real_connect(_POSTGRES_URL)
        if schema not in schemas:
            conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
            schemas.add(schema)
        conn._raw.execute(f"SET search_path TO {schema}")
        conn.commit()
        return conn

    def connect_for_test(database):
        conn = connect(database)
        conn.cursor = lambda: TestCursor(conn)
        return conn

    def sqlite_connect(database, *args, **kwargs):
        if str(database) == ":memory:":
            return real_sqlite_connect(database, *args, **kwargs)
        return connect_for_test(database)

    db_engine.connect, sqlite3.connect = connect, sqlite_connect
    yield
    db_engine.connect, sqlite3.connect = real_connect, real_sqlite_connect
    conn = real_connect(_POSTGRES_URL)
    for schema in schemas:
        conn._raw.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        conn._raw.commit()
    conn.close()


@pytest.fixture(autouse=True)
def _keep_llm_settings_inside_one_test(monkeypatch):
    """加载配置会把密钥写进环境变量；不还原的话，同一进程里后面的测试会真的去联网。"""
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
