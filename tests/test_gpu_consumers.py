"""Physical GPU assignments must remain correct across CUDA consumers."""

import os
from queue import Queue
from types import SimpleNamespace

import pytest

from vat.embedder.ffmpeg_wrapper import FFmpegWrapper, _NvencSessionManager
from vat.pipeline import scheduler as scheduler_module
from vat.utils.gpu import GPUInfo


def _gpu(index):
    return GPUInfo(index, f'GPU {index}', 24564, 4, 24207, 0, f'GPU-{index}')


@pytest.mark.parametrize('mask', [None, '2', 'GPU-3', 'GPU-2,GPU-3'])
def test_ffmpeg_maps_physical_identity_through_driver_uuid(monkeypatch, mask):
    if mask is None:
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
        uuids = ['GPU-0', 'GPU-2', 'GPU-3']
    elif mask == 'GPU-2,GPU-3':
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
        uuids = ['GPU-2', 'GPU-3']
    else:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
        uuids = ['GPU-3']
    monkeypatch.setattr('vat.utils.gpu.get_gpu_info', lambda index: _gpu(index))
    monkeypatch.setattr('vat.utils.gpu._get_cuda_device_uuids', lambda: uuids)
    wrapper = object.__new__(FFmpegWrapper)

    assert wrapper._resolve_ffmpeg_gpu_id(3) == uuids.index('GPU-3')


def test_ffmpeg_refuses_invisible_physical_card_instead_of_raw_ordinal(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2')
    monkeypatch.setattr('vat.utils.gpu.get_gpu_info', lambda index: _gpu(index))
    monkeypatch.setattr('vat.utils.gpu._get_cuda_device_uuids', lambda: ['GPU-3'])
    wrapper = object.__new__(FFmpegWrapper)

    with pytest.raises(RuntimeError, match='不在 CUDA 可见设备'):
        wrapper._resolve_ffmpeg_gpu_id(2)


def test_nvenc_initialization_and_cached_selection_respect_visible_boundary(monkeypatch):
    visible = [2, 3]
    monkeypatch.setattr('vat.utils.gpu.get_visible_gpu_ids', lambda: list(visible))
    manager = _NvencSessionManager()
    manager.init(max_per_gpu=2)
    assert set(manager._semaphores) == {2, 3}
    manager._active_sessions[3] = 1
    assert manager.select_gpu() == 2

    visible[:] = [3]
    assert manager.select_gpu() == 3


def test_nvenc_initialization_failure_does_not_create_fallback_state(monkeypatch):
    monkeypatch.setattr('vat.utils.gpu.get_visible_gpu_ids', lambda: [])
    manager = _NvencSessionManager()

    with pytest.raises(RuntimeError, match='没有健康且 CUDA 可见'):
        manager.init()

    assert manager._initialized is False
    assert manager._semaphores == {}


def test_mask_violation_uses_mapped_cuda_ordinal_and_physical_session(monkeypatch, tmp_path):
    wrapper = object.__new__(FFmpegWrapper)
    monkeypatch.setattr('vat.embedder.ffmpeg_wrapper._nvenc_manager.init', lambda: None)
    monkeypatch.setattr('vat.embedder.ffmpeg_wrapper._nvenc_manager.select_gpu', lambda: 3)
    acquired = []
    monkeypatch.setattr('vat.embedder.ffmpeg_wrapper._nvenc_manager.acquire',
                        lambda gpu_id, timeout: acquired.append(gpu_id) or True)
    monkeypatch.setattr('vat.utils.gpu.get_cuda_device_index', lambda gpu_id: 0)

    gpu_id, command = wrapper._plan_mask_violation_execution(
        video_path=tmp_path / 'input.mp4', output_path=tmp_path / 'output.mp4',
        vf='null', af='anull', video_info={}, gpu_device='auto',
    )

    assert gpu_id == 3
    assert acquired == [3]
    assert command[command.index('-hwaccel_device') + 1] == '0'
    assert command[command.index('-gpu') + 1] == '0'


def test_mask_violation_rejects_invalid_device_before_acquiring_session(monkeypatch, tmp_path):
    wrapper = object.__new__(FFmpegWrapper)
    monkeypatch.setattr('vat.embedder.ffmpeg_wrapper._nvenc_manager.init', lambda: None)
    monkeypatch.setattr('vat.embedder.ffmpeg_wrapper._nvenc_manager.acquire',
                        lambda *args, **kwargs: pytest.fail('must not acquire a fallback GPU'))

    with pytest.raises(ValueError, match='无效的 GPU 设备格式'):
        wrapper._plan_mask_violation_execution(
            video_path=tmp_path / 'input.mp4', output_path=tmp_path / 'output.mp4',
            vf='null', af='anull', video_info={}, gpu_device='cuda:invalid',
        )


def test_scheduler_uses_spawn_to_avoid_inheriting_initialized_cuda():
    assert scheduler_module.Process._start_method == 'spawn'


def test_multi_scheduler_filters_bad_or_invisible_cards_before_assignment(monkeypatch):
    reports = Queue()
    assigned = []

    class FakeProcess:
        def __init__(self, target, args):
            self.args = args
            self.exitcode = 0

        def start(self):
            gpu_id, videos, _, _, result_queue = self.args
            assigned.append((gpu_id, list(videos)))
            result_queue.put({'gpu_id': gpu_id, 'total_videos': len(videos),
                              'failed_video_ids': [], 'stopped_early': False})

        def join(self):
            pass

    monkeypatch.setattr(scheduler_module, 'Process', FakeProcess)
    monkeypatch.setattr(scheduler_module, 'Queue', lambda: reports)
    monkeypatch.setattr('vat.utils.gpu.get_visible_gpu_ids', lambda: [2, 3])
    scheduler = object.__new__(scheduler_module.MultiGPUScheduler)
    scheduler.gpu_devices = [0, 1, 2, 3]

    result = scheduler.run(['a', 'b', 'c'])

    assert assigned == [(2, ['a', 'c']), (3, ['b'])]
    assert result.total_videos == 3
    assert result.failed_video_ids == []


def test_multi_scheduler_refuses_empty_healthy_visibility(monkeypatch):
    monkeypatch.setattr('vat.utils.gpu.get_visible_gpu_ids', lambda: [])
    monkeypatch.setattr(scheduler_module, 'Process',
                        lambda **kwargs: pytest.fail('must not spawn a fallback GPU'))
    scheduler = object.__new__(scheduler_module.MultiGPUScheduler)
    scheduler.gpu_devices = [1]

    with pytest.raises(RuntimeError, match='没有健康可见设备'):
        scheduler.run(['video'])


@pytest.mark.parametrize('mask', ['2', 'GPU-3', ''])
def test_single_scheduler_retains_parent_boundary_and_rejects_outside_assignment(monkeypatch, mask):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    monkeypatch.setattr('vat.utils.gpu.get_visible_gpu_ids', lambda: [] if mask == '' else [3])
    scheduler = object.__new__(scheduler_module.SingleGPUScheduler)
    scheduler.gpu_id = 2

    with pytest.raises(RuntimeError, match='不在父进程可见设备'):
        scheduler.run(['video'])

    assert os.environ['CUDA_VISIBLE_DEVICES'] == mask


def test_single_scheduler_preserves_valid_parent_uuid_mask(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-3,GPU-2')
    monkeypatch.setattr('vat.utils.gpu.get_visible_gpu_ids', lambda: [3, 2])
    monkeypatch.setattr(scheduler_module, 'run_video_batch',
                        lambda **kwargs: scheduler_module.BatchRunResult(total_videos=1))
    scheduler = object.__new__(scheduler_module.SingleGPUScheduler)
    scheduler.gpu_id = 2
    scheduler.config = SimpleNamespace(downloader=SimpleNamespace(youtube=SimpleNamespace(download_delay=0)))
    scheduler.db = object()

    result = scheduler.run(['video'])

    assert result.total_videos == 1
    assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-3,GPU-2'
