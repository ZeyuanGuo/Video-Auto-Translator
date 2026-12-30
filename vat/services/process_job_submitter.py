"""
业务层的视频处理任务提交通道。

用于让 service 依赖一个轻量的“提交 process job”能力，
而不是直接依赖 Web 层的 JobManager。
"""
from types import SimpleNamespace
from typing import Callable, List, Optional

from vat.config import Config


def _build_job_manager(db_path: str, config_path: Optional[str] = None, output_dir: str = ""):
    from vat.web.jobs import JobManager, job_log_dir

    storage = SimpleNamespace(database_path=db_path, output_dir=output_dir)
    return JobManager(db_path, str(job_log_dir(storage)), config_path=config_path)


def build_process_job_reconciler(db_path: str, output_dir: str = "") -> Callable[[], None]:
    """Build the JobManager-owned status refresh used before Watch retries.

    Refreshing before submission fixes the previous job's terminal result
    before a retry can replace the latest task records, without a Web request.
    """
    return _build_job_manager(db_path, output_dir=output_dir).cleanup_all_orphaned_running_tasks


def build_process_job_submitter(
    config: Config,
    config_path: Optional[str] = None,
) -> Callable[..., Optional[str]]:
    """
    构造一个基于 JobManager 的 process job submitter。

    返回的 callable 只暴露业务层需要的参数。
    """
    job_manager = _build_job_manager(
        str(config.storage.database_path), config_path, str(config.storage.output_dir))

    def submitter(
        *,
        video_ids: List[str],
        steps: List[str],
        gpu_device: str,
        force: bool,
        concurrency: int,
        playlist_id: str,
        fail_fast: bool,
    ) -> Optional[str]:
        return job_manager.submit_process_job(
            video_ids=video_ids,
            steps=steps,
            gpu_device=gpu_device,
            force=force,
            concurrency=concurrency,
            playlist_id=playlist_id,
            fail_fast=fail_fast,
        )

    return submitter
