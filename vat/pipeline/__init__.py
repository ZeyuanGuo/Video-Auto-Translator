"""
流水线编排模块
"""
# Keep the submodule object available on the package even when a test or
# long-lived Web process reloads ``vat.pipeline`` while ``vat.pipeline.scheduler``
# remains cached in ``sys.modules``.  Without this explicit binding,
# ``unittest.mock.patch('vat.pipeline.scheduler...')`` can fail intermittently.
from . import scheduler as scheduler

from .executor import (
    VideoProcessor,
    create_video_from_url,
    create_video_from_source,
    detect_source_type,
    resolve_video_identity_from_source,
)
from .scheduler import MultiGPUScheduler, SingleGPUScheduler, BatchRunResult, run_video_batch, schedule_videos
from .progress import ProgressTracker, ProgressEvent

__all__ = [
    'VideoProcessor',
    'create_video_from_url',
    'create_video_from_source',
    'detect_source_type',
    'resolve_video_identity_from_source',
    'MultiGPUScheduler',
    'SingleGPUScheduler',
    'BatchRunResult',
    'run_video_batch',
    'schedule_videos',
    'ProgressTracker',
    'ProgressEvent',
]
