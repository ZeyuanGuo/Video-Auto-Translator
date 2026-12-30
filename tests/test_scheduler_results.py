"""Worker exit codes and result messages must agree before reporting success."""

from queue import Empty
from types import SimpleNamespace

import pytest

import vat.pipeline.scheduler as scheduler_module


@pytest.mark.parametrize("exit_code,report,expected", [
    (0, None, ["video"]),
    (1, {"total_videos": 1, "failed_video_ids": [], "stopped_early": False}, ["video"]),
    (0, {"total_videos": 1, "failed_video_ids": [], "stopped_early": False}, []),
    (0, {"total_videos": 1, "failed_video_ids": ["video"], "stopped_early": False}, ["video"]),
])
def test_worker_requires_successful_exit_and_result(monkeypatch, exit_code, report, expected):
    class ResultQueue:
        def get(self, timeout):
            if report is None:
                raise Empty
            return {"gpu_id": 2, **report}

    class Process:
        def __init__(self, **kwargs):
            self.exitcode = exit_code

        def start(self):
            pass

        def join(self):
            pass

    monkeypatch.setattr(scheduler_module, "Queue", ResultQueue)
    monkeypatch.setattr(scheduler_module, "Process", Process)
    monkeypatch.setattr('vat.utils.gpu.get_visible_gpu_ids', lambda: [2])
    scheduler = object.__new__(scheduler_module.MultiGPUScheduler)
    scheduler.gpu_devices = [2]
    scheduler.config = SimpleNamespace()

    result = scheduler.run(["video"])

    assert result.total_videos == 1
    assert result.failed_video_ids == expected

