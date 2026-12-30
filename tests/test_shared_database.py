"""同一个视频被两处同时修改、几台机器共用数据库时的行为。"""
import os
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from datetime import datetime

import pytest

from vat import db_engine
from vat.database import Database
from vat.models import SourceType, Task, TaskStatus, TaskStep, Video
from vat.storage import StorageOffline
from vat.utils import process
from vat.utils.resource_lock import ResourceLock
from vat.web.jobs import JobManager, JobStatus

_URL = os.environ.get("VAT_TEST_POSTGRES_URL", "")
needs_server = pytest.mark.skipif(not _URL, reason="需要 VAT_TEST_POSTGRES_URL")


@pytest.fixture
def server_url():
    """独立的临时数据库，用后删除。"""
    import psycopg
    name = f"vat_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(_URL, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
        yield _URL.rsplit("/", 1)[0] + f"/{name}"
        db_engine._heartbeats.clear()
        for key in [k for k in db_engine._pools if k[1].endswith(name)]:
            db_engine._pools.pop(key).close(timeout=1)
        admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


def _video(video_id="v1", **metadata):
    return Video(id=video_id, source_type=SourceType.YOUTUBE,
                 source_url=f"https://youtu.be/{video_id}", title="标题", metadata=metadata)


class TestPublicationIsNeverLost:
    @pytest.fixture
    def db(self, tmp_path):
        return Database(str(tmp_path / "db.sqlite"))

    def test_stale_writer_does_not_erase_or_revert_publication(self, db):
        db.add_video(_video(translated={"title": "旧"}))
        db.patch_metadata("v1", {"bilibili_ops": {"upload": {"state": "pending"}}})
        stale = db.get_video("v1").metadata
        db.patch_metadata("v1", {"bilibili_bvid": "BV1", "bilibili_aid": 7,
                                 "bilibili_ops": {"upload": {"state": "verified"}}})
        db.patch_metadata("v1", {"bilibili_violation_ranges": [[1, 2]], "bilibili_season_added": True})

        db.update_video("v1", metadata={**stale, "translated": {"title": "新"}})

        metadata = db.get_video("v1").metadata
        assert metadata["translated"] == {"title": "新"}
        assert (metadata["bilibili_bvid"], metadata["bilibili_aid"]) == ("BV1", 7)
        assert metadata["bilibili_ops"]["upload"]["state"] == "verified"
        assert metadata["bilibili_violation_ranges"] == [[1, 2]] and metadata["bilibili_season_added"]

    def test_other_fields_can_still_be_removed(self, db):
        db.add_video(_video(unavailable=True, translated={}))
        db.update_video("v1", metadata={"translated": {}})
        assert "unavailable" not in db.get_video("v1").metadata

    def test_operations_do_not_overwrite_each_other(self, db):
        db.add_video(_video())
        threads = [threading.Thread(target=db.patch_metadata, args=(
            "v1", {"bilibili_ops": {f"op{i}": {"state": "verified"}}, f"key{i}": i})) for i in range(12)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        metadata = db.get_video("v1").metadata
        assert len(metadata["bilibili_ops"]) == 12 and all(metadata[f"key{i}"] == i for i in range(12))


class TestOneVideoOneWorker:
    def test_second_worker_waits_and_then_continues(self, tmp_path):
        from vat.pipeline.executor import VideoProcessor
        db = Database(str(tmp_path / "db.sqlite"))
        db.add_video(_video())
        busy, overlaps, messages = threading.Lock(), [], []

        def work(self, steps):
            overlaps.append(not busy.acquire(blocking=False))
            time.sleep(0.5)
            busy.release()
            return True

        def run():
            worker = object.__new__(VideoProcessor)
            worker.db, worker.video_id, worker.video = db, "v1", None
            worker.progress_callback = messages.append
            worker._process = work.__get__(worker)
            assert worker.process(["embed"])

        threads = [threading.Thread(target=run) for _ in range(3)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert overlaps == [False] * 3
        assert messages == ["这个视频正在由另一个任务处理，等它结束后继续"] * 2


    def test_two_waiters_never_both_take_over_a_dead_lock(self, tmp_path):
        path = str(tmp_path / "db.sqlite")
        for attempt in range(15):
            dead = ResourceLock(path, f"video:{attempt}")
            dead._pid = 2 ** 22 + 1  # 不存在的进程
            assert dead._try_acquire()
            barrier, winners = threading.Barrier(6), []

            def compete():
                lock = ResourceLock(path, f"video:{attempt}")
                barrier.wait()
                if lock._try_acquire():
                    winners.append(lock)

            threads = [threading.Thread(target=compete) for _ in range(6)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            assert len(winners) == 1

    def test_worker_stops_after_its_video_was_taken_over(self, tmp_path, monkeypatch):
        from vat.pipeline.executor import VideoProcessor
        from vat.utils import resource_lock
        monkeypatch.setattr(resource_lock, "_HEARTBEAT_INTERVAL", 0.1)
        db = Database(str(tmp_path / "db.sqlite"))
        db.add_video(_video())
        done, messages = [], []

        def step(self, step):
            done.append(step.value)
            with db.get_connection() as conn:
                conn.execute("UPDATE resource_locks SET holder_token = 'someone-else'")
            time.sleep(0.5)
            return True

        worker = object.__new__(VideoProcessor)
        worker.db, worker.video_id, worker.video = db, "v1", db.get_video("v1")
        worker.progress_callback = worker._progress_with_tracker = messages.append
        worker.logger, worker.force, worker.gpu_id = db_engine.logger, False, None
        worker._auto_apply_playlist_prompts = worker._log_stage_context = lambda *_: None
        worker._resolve_stage_gaps = lambda steps: steps
        worker._execute_step = step.__get__(worker)
        assert not worker.process(["whisper", "embed", "upload"])
        assert done == ["whisper"] and "由另一台机器接手" in messages[-1]


def _on_other_host(url, code, *arguments, wait=True, env=None):
    """在另一个进程里以另一台机器的身份运行代码。"""
    script = textwrap.dedent("""
        import sys, time, os
        from vat.utils import process
        process.host_id = lambda: "other-host"
        from vat import db_engine
        db_engine._HEARTBEAT_INTERVAL_S = 0.3
        url = sys.argv[1]
    """) + textwrap.dedent(code)
    child = subprocess.Popen([sys.executable, "-c", script, url, *arguments],
                             stdout=subprocess.PIPE, text=True, start_new_session=True, env={**os.environ, **(env or {})})
    if wait:
        output, _ = child.communicate(timeout=30)
        assert child.returncode == 0, output
        return output.strip()
    assert child.stdout.readline().strip() == "READY"
    return child


@needs_server
class TestSeveralMachines:
    RUNNING_TASK = """
        from vat.database import Database
        from vat.models import TaskStep, TaskStatus
        db = Database(url)
        db.update_task_status("v1", TaskStep.EMBED, TaskStatus.RUNNING)
        print("READY", flush=True); time.sleep(60)
    """

    @pytest.fixture
    def fast(self, monkeypatch):
        monkeypatch.setattr(db_engine, "_HEARTBEAT_TIMEOUT_S", 1.5)

    def test_running_task_on_other_machine_is_respected_then_taken_over(self, server_url, fast):
        db = Database(server_url)
        db.add_video(_video())
        child = _on_other_host(server_url, self.RUNNING_TASK, wait=False)
        try:
            time.sleep(2)
            assert db.recover_stale_running_tasks(stale_after_seconds=0) == 0
        finally:
            child.kill()
            child.wait()
        assert db.get_task("v1", TaskStep.EMBED).status == TaskStatus.RUNNING
        time.sleep(2)
        assert db.recover_stale_running_tasks(stale_after_seconds=0) == 1
        assert db.get_task("v1", TaskStep.EMBED).status == TaskStatus.FAILED

    def test_same_process_number_on_other_machine_is_not_confused(self, server_url, fast):
        db = Database(server_url)
        db.add_video(_video())
        db.update_task_status("v1", TaskStep.EMBED, TaskStatus.RUNNING)
        with db.get_connection() as conn:
            conn.execute("UPDATE tasks SET owner_started_at = ?",
                         (f"other-host|{process.identity(os.getpid())}",))
        assert db.recover_stale_running_tasks(stale_after_seconds=0) == 1

    def test_cancel_reaches_job_on_other_machine(self, server_url, tmp_path):
        db = Database(server_url)
        jobs = JobManager(server_url, str(tmp_path))
        child = _on_other_host(server_url, """
            db_engine.ensure_heartbeat(url)
            conn = db_engine.connect(url)
            conn.execute("INSERT INTO web_jobs (job_id, video_ids, steps, status, pid, owner, created_at)"
                         " VALUES ('j1', '[]', '[\\"watch\\"]', 'running', ?, ?, ?)",
                         (os.getpid(), db_engine.owner_marker(url, os.getpid()), "2026-01-01 00:00:00"))
            conn.commit(); conn.close()
            print("READY", flush=True); time.sleep(60)
        """, wait=False)
        try:
            assert jobs._is_owner_alive(child.pid, jobs.get_job("j1").owner)
            assert jobs.cancel_job("j1")
            assert child.wait(timeout=10) != 0
        finally:
            child.kill()

    def test_job_started_moments_ago_is_not_reported_dead(self, server_url, tmp_path):
        Database(server_url)
        jobs = JobManager(server_url, str(tmp_path))
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            db_engine.report_child(server_url, child.pid)
            owner = db_engine.owner_marker(server_url, child.pid)
            alive = _on_other_host(server_url, """
                print(db_engine.remote_owner_alive(url, sys.argv[2], int(sys.argv[3])))
            """, owner, str(child.pid))
            assert alive == "True"
        finally:
            child.kill()

    def test_only_one_machine_gets_the_video(self, server_url, tmp_path, monkeypatch):
        db = Database(server_url)
        db.add_video(_video())
        code = """
            from vat.web.jobs import JobManager, JobConflictError
            JobManager._start_job_process = lambda self, *a: None
            try:
                JobManager(url, sys.argv[2]).submit_process_job(video_ids=["v1"], steps=["embed"])
                print("WON")
            except JobConflictError:
                print("BUSY")
        """
        results = []
        threads = [threading.Thread(target=lambda: results.append(
            _on_other_host(server_url, code, str(tmp_path)))) for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert sorted(results) == ["BUSY", "BUSY", "BUSY", "WON"]

    def test_lock_holder_on_other_machine_blocks_until_it_stops_reporting(self, server_url, monkeypatch):
        holder = _on_other_host(server_url, """
            from vat.utils import resource_lock
            resource_lock._HEARTBEAT_INTERVAL = 0.3
            resource_lock.ResourceLock(url, "upload").acquire()
            print("READY", flush=True); time.sleep(60)
        """, wait=False)
        monkeypatch.setattr("vat.utils.resource_lock._HEARTBEAT_TIMEOUT", 1.5)
        monkeypatch.setattr("vat.utils.resource_lock._HEARTBEAT_INTERVAL", 0.5)
        waiting = ResourceLock(server_url, "upload", timeout_seconds=1)
        try:
            with pytest.raises(TimeoutError):
                waiting.acquire()
        finally:
            holder.kill()
            holder.wait()
        time.sleep(1.6)
        assert ResourceLock(server_url, "upload", timeout_seconds=3).acquire()

    def test_running_lock_survives_a_long_database_outage(self, server_url, monkeypatch):
        """数据库停机后恢复，所有锁看起来都已超时；仍在工作的机器先报到，锁不会被抢走。"""
        monkeypatch.setattr("vat.utils.resource_lock._HEARTBEAT_INTERVAL", 0.5)
        holder = ResourceLock(server_url, "video:v1")
        holder._holder_token = "other-host|token"
        assert holder.acquire()
        with db_engine.connect(server_url) as conn:
            conn.execute("UPDATE resource_locks SET last_activity_at = '2026-01-01T00:00:00'")
        with pytest.raises(TimeoutError):
            ResourceLock(server_url, "video:v1", timeout_seconds=3).acquire()
        assert not holder.lost
        holder.release()

    def test_wrong_clock_does_not_matter(self, server_url):
        holder = ResourceLock(server_url, "video:v1")
        holder._holder_token = "other-host|token"
        assert holder.acquire()
        won = _on_other_host(server_url, """
            import datetime as real
            class Ahead(real.datetime):
                @classmethod
                def now(cls, tz=None):
                    return real.datetime.now(tz) + real.timedelta(hours=1)
            from vat.utils import resource_lock
            resource_lock.datetime = db_engine.datetime = Ahead
            process.host_id = lambda: "third-host"
            resource_lock._HEARTBEAT_INTERVAL = 0.01
            lock = resource_lock.ResourceLock(url, "video:v1")
            print([lock._try_acquire(), time.sleep(0.1), lock._try_acquire()][::2])
        """)
        assert won == "[False, False]"
        holder.release()

    def test_task_times_come_from_the_database_server(self, server_url):
        """时钟快一小时的机器留下的任务，崩溃后也能马上被接手。"""
        db = Database(server_url)
        db.add_video(_video())
        _on_other_host(server_url, """
            import datetime as real
            class Ahead(real.datetime):
                @classmethod
                def now(cls, tz=None):
                    return real.datetime.now(tz) + real.timedelta(hours=1)
            from vat import database
            from vat.models import TaskStatus, TaskStep
            database.datetime = Ahead
            database.Database(url).update_task_status("v1", TaskStep.WHISPER, TaskStatus.RUNNING)
        """)
        task = db.get_task("v1", TaskStep.WHISPER)
        assert abs((datetime.now() - task.started_at).total_seconds()) < 60

    def test_empty_metadata_is_read_as_nothing(self, server_url):
        with db_engine.connect(server_url) as conn:
            db_engine.prepare_database(conn)
            assert conn.execute("SELECT json_extract('', '$.scene') AS v").fetchone()["v"] is None

    def test_downloaders_and_uploader_lock_in_the_shared_database(self, server_url):
        """地址里的两个斜杠曾被当成路径压成一个，下载和投稿一开始就失败。"""
        from vat.downloaders import DirectURLDownloader, YouTubeDownloader
        from vat.uploaders.bilibili import BilibiliUploader
        Database(server_url)
        for owner in (YouTubeDownloader(lock_db_path=server_url), DirectURLDownloader(lock_db_path=server_url),
                      BilibiliUploader("account.json", lock_db_path=server_url)):
            lock = ResourceLock(owner.lock_db_path, "download")
            assert lock.acquire()
            with db_engine.connect(server_url) as conn:
                assert conn.execute("SELECT count(*) AS n FROM resource_locks").fetchone()["n"] == 1
            lock.release()

    def test_reused_process_number_is_a_different_process(self, server_url, monkeypatch):
        Database(server_url)
        db_engine.report_child(server_url, os.getpid())
        old = db_engine.owner_marker(server_url, os.getpid())
        assert db_engine.stop_remote_owner(server_url, old, os.getpid())
        assert db_engine._report(server_url, os.getpid())
        monkeypatch.setattr(process, "identity", lambda _pid: "later")
        assert not db_engine._report(server_url, os.getpid())  # 不继承上一个进程的停止请求
        assert not db_engine.remote_owner_alive(server_url, old, os.getpid())
        assert not db_engine.stop_remote_owner(server_url, old, os.getpid())

    def test_taking_over_a_watch_from_another_machine(self, server_url, monkeypatch):
        from types import SimpleNamespace
        from vat.services.watch_service import WatchService
        watch = object.__new__(WatchService)
        watch.db, watch._pid, watch._session_id = Database(server_url), os.getpid(), "new"
        watch.interval_minutes, watch.stages, watch.gpu_device, watch.concurrency = 1, [], "auto", 1
        watch.fail_fast, watch.once, watch.force, watch.playlist_ids = False, True, True, ["p"]
        child = _on_other_host(server_url, """
            import json
            Database = __import__("vat.database", fromlist=["Database"]).Database
            from vat.services.watch_service import WatchService
            Database(url)
            db_engine.ensure_heartbeat(url)
            with db_engine.connect(url) as conn:
                conn.execute("INSERT INTO watch_sessions (session_id, playlist_ids, status, pid, config, started_at)"
                             " VALUES ('old', '[\\"p\\"]', 'running', ?, ?, '2026-01-01')",
                             (os.getpid(), json.dumps({"pid_identity": db_engine.owner_marker(url, os.getpid())})))
            print("READY", flush=True); time.sleep(60)
        """, wait=False)
        try:
            started = time.monotonic()
            watch._create_session()
            assert time.monotonic() - started < 5
            assert child.wait(timeout=10) != 0
        finally:
            child.kill()

    def test_lost_connections_are_not_used_up(self, server_url):
        import psycopg
        Database(server_url)
        for _ in range(40):  # 多于连接池的容量
            conn = db_engine.connect(server_url)
            conn.execute("SELECT 1")
            with psycopg.connect(server_url, autocommit=True) as admin:
                admin.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                              "WHERE datname = current_database() AND pid <> pg_backend_pid()")
            conn.close()
        with db_engine.connect(server_url) as conn:
            assert conn.execute("SELECT 1 AS one").fetchone()["one"] == 1

    def test_job_logs_wait_for_the_storage_and_open_on_every_machine(self, server_url, tmp_path, monkeypatch):
        here, there = tmp_path / "here", tmp_path / "there"
        here.mkdir()
        db = Database(server_url, output_base_dir=str(here))
        db.add_video(_video())
        db.update_task_status("v1", TaskStep.DOWNLOAD, TaskStatus.COMPLETED)
        jobs = JobManager(server_url, str(here / "_job_logs"))
        monkeypatch.setattr(jobs, "_build_tools_command", lambda *_: [sys.executable, "-c", "print('[SUCCESS] 好了')"])
        with pytest.raises(StorageOffline):
            jobs.submit_job([], ["watch"], task_type="watch")
        assert not list(here.iterdir())  # 没有写进空的挂载点

        (here / "v1").mkdir()
        job_id = jobs.submit_job([], ["watch"], task_type="watch")
        os.waitpid(jobs.get_job(job_id).pid, 0)
        here.rename(there)  # 另一台机器上的挂载位置
        jobs.update_job_status(job_id)
        assert jobs.get_job(job_id).status == JobStatus.RUNNING  # 这台的存储断开了，不下结论
        other = JobManager(server_url, str(there / "_job_logs"))
        assert other.get_log_content(job_id) == ["[SUCCESS] 好了"]
        other.update_job_status(job_id)
        assert other.get_job(job_id).status == JobStatus.COMPLETED

    def test_database_restart_is_survived(self, server_url):
        """连接被服务器断开后，下一次操作自动重新连接。"""
        import psycopg
        db = Database(server_url)
        db.add_video(_video())
        with psycopg.connect(server_url, autocommit=True) as admin:
            admin.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                          "WHERE datname = current_database() AND pid <> pg_backend_pid()")
        assert db.get_video("v1").title == "标题"
        db.patch_metadata("v1", {"a": 1})
        assert db.get_video("v1").metadata["a"] == 1

    def test_password_is_not_shown(self):
        assert "secret" not in db_engine.describe("postgresql://vat:secret@nas:5432/vat")


@needs_server
@pytest.mark.skipif(bool(os.environ.get("VAT_TEST_ALL_ON_POSTGRES")), reason="需要真实的 SQLite 文件")
class TestMoveDatabase:
    def _source(self, tmp_path):
        path = tmp_path / "old.db"
        db = Database(str(path))
        for i in range(30):
            db.add_video(_video(f"v{i}", n=i, text="中文'\"%?\\", bilibili_aid=i))
            db.add_task(Task(video_id=f"v{i}", step=TaskStep.DOWNLOAD, status=TaskStatus.COMPLETED))
        db.update_task_status("v0", TaskStep.SPLIT, TaskStatus.RUNNING)  # 进程标识是纯数字文本
        JobManager(str(path), str(tmp_path))
        return path

    def test_every_value_is_identical_and_new_rows_continue(self, tmp_path, server_url):
        sys.path.insert(0, "scripts")
        from move_database import move
        path = self._source(tmp_path)
        before = path.read_bytes()
        counts = move(str(path), server_url, report=lambda _m: None)
        assert (counts["videos"], counts["tasks"]) == (30, 31) and path.read_bytes() == before
        old, new = Database(str(path)), Database(server_url)
        for i in range(30):
            a, b = old.get_video(f"v{i}"), new.get_video(f"v{i}")
            assert (a.metadata, a.created_at, a.title) == (b.metadata, b.created_at, b.title)
        assert new.add_task(Task(video_id="v0", step=TaskStep.EMBED, status=TaskStatus.PENDING)) == 32
        with pytest.raises(SystemExit, match="已经有视频"):
            move(str(path), server_url, report=lambda _m: None)

    def test_mismatch_changes_nothing(self, tmp_path, server_url, monkeypatch):
        sys.path.insert(0, "scripts")
        import move_database
        path = self._source(tmp_path)
        real = db_engine._ServerCursor.executemany

        def lossy(self, sql, rows):
            return real(self, sql, rows[:-1] if '"tasks"' in sql else rows)

        monkeypatch.setattr(db_engine._ServerCursor, "executemany", lossy)
        with pytest.raises(SystemExit, match="核对不一致"):
            move_database.move(str(path), server_url, report=lambda _m: None)
        assert Database(server_url).list_videos() == []

    @pytest.fixture
    def shanghai(self, monkeypatch):
        monkeypatch.setenv("TZ", "Asia/Shanghai")
        time.tzset()
        yield
        monkeypatch.undo()
        time.tzset()

    @pytest.mark.parametrize("tz", ["UTC", "America/New_York"])
    def test_machine_in_another_timezone_is_not_mistaken_for_dead(self, server_url, shanghai, tz):
        """容器默认是 UTC。时间差 8 小时不能被当成“8 小时没有响应”而抢走它的锁。"""
        Database(server_url)
        child = _on_other_host(server_url, """
            from vat.database import Database
            from vat.utils.resource_lock import ResourceLock
            Database(url)
            ResourceLock(url, "video:v1").acquire()
            print("READY", flush=True); time.sleep(60)
        """, wait=False, env={"TZ": tz})
        try:
            with pytest.raises(TimeoutError):
                ResourceLock(server_url, "video:v1", timeout_seconds=1).acquire()
        finally:
            child.kill()
        assert _on_other_host(server_url, """
            from datetime import datetime
            from vat.database import Database
            Database(url); print(datetime.now().astimezone().utcoffset())
        """, env={"TZ": tz}) == "8:00:00"

    def test_machine_without_timezone_data_uses_the_offset(self, server_url, shanghai):
        Database(server_url)
        assert _on_other_host(server_url, """
            from datetime import datetime
            db_engine._known_timezone = lambda name: False
            from vat.database import Database
            Database(url); print(datetime.now().astimezone().utcoffset(), os.environ["TZ"])
        """, env={"TZ": "UTC"}) == "8:00:00 <+0800>-8:00"
