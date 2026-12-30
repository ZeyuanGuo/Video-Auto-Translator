"""
utils/gpu.py 单元测试

测试 GPU 设备解析、最佳 GPU 选择（全部通过 mock 避免真实 GPU 依赖）。
"""
import os
import subprocess
from unittest.mock import Mock, patch

import pytest
import vat.utils.gpu as gpu_module
from vat.utils.gpu import (
    resolve_gpu_device, select_best_gpu, GPUInfo,
    set_cuda_visible_devices, check_gpu_free_memory, get_available_gpus,
    get_cuda_device_index, get_gpu_uuid, get_visible_gpu_ids, get_gpu_for_subprocess,
)


def _gpu(index, free_mb, used_mb=2000, total_mb=8000, util=50):
    return GPUInfo(
        index=index, name=f"GPU {index}",
        memory_total_mb=total_mb, memory_used_mb=used_mb,
        memory_free_mb=free_mb, utilization_percent=util,
        uuid=f"GPU-{index}",
    )


class TestGPUInfo:

    def test_memory_utilization_percent(self):
        g = _gpu(0, free_mb=4000, used_mb=4000, total_mb=8000)
        assert abs(g.memory_utilization_percent - 50.0) < 0.1

    def test_memory_utilization_zero_total(self):
        g = GPUInfo(index=0, name="X", memory_total_mb=0,
                    memory_used_mb=0, memory_free_mb=0, utilization_percent=0,
                    uuid="GPU-zero")
        assert g.memory_utilization_percent == 100.0


class TestResolvGpuDevice:

    @pytest.fixture(autouse=True)
    def unrestricted_visibility(self, monkeypatch):
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)

    def test_cpu_explicit(self):
        device_str, gpu_id = resolve_gpu_device("cpu", allow_cpu_fallback=True)
        assert device_str == "cpu"
        assert gpu_id is None

    def test_invalid_device(self):
        with pytest.raises(ValueError, match="无效"):
            resolve_gpu_device("invalid_device")

    @patch('vat.utils.gpu.select_best_gpu', return_value=0)
    def test_auto_selects_gpu(self, mock_select):
        device_str, gpu_id = resolve_gpu_device("auto")
        assert device_str == "cuda"
        assert gpu_id == 0

    @patch('vat.utils.gpu.select_best_gpu', return_value=None)
    def test_auto_no_gpu_with_fallback(self, mock_select):
        device_str, gpu_id = resolve_gpu_device("auto", allow_cpu_fallback=True)
        assert device_str == "cpu"
        assert gpu_id is None

    @patch('vat.utils.gpu.select_best_gpu', return_value=None)
    def test_auto_no_gpu_without_fallback(self, mock_select):
        with pytest.raises(RuntimeError, match="GPU 自动选择失败"):
            resolve_gpu_device("auto", allow_cpu_fallback=False)

    @patch('vat.utils.gpu.get_gpu_info')
    def test_cuda_n_format(self, mock_info):
        mock_info.return_value = _gpu(1, free_mb=6000)
        device_str, gpu_id = resolve_gpu_device("cuda:1")
        assert device_str == "cuda"
        assert gpu_id == 1

    @patch('vat.utils.gpu.get_gpu_info', return_value=None)
    @patch('vat.utils.gpu.get_available_gpus', return_value=[])
    def test_cuda_n_nonexistent(self, mock_gpus, mock_info):
        with pytest.raises(RuntimeError, match="不存在"):
            resolve_gpu_device("cuda:99")

    def test_cuda_bad_format(self):
        with pytest.raises(ValueError, match="无效"):
            resolve_gpu_device("cuda:abc")


class TestSelectBestGpu:

    @pytest.fixture(autouse=True)
    def mocked_visible_devices(self, monkeypatch):
        monkeypatch.setattr('vat.utils.gpu.get_visible_gpu_ids', lambda: [0, 1])

    @patch('vat.utils.gpu.get_available_gpus')
    def test_selects_lowest_utilization(self, mock_gpus):
        mock_gpus.return_value = [
            _gpu(0, free_mb=2000, used_mb=6000),
            _gpu(1, free_mb=6000, used_mb=2000),
        ]
        assert select_best_gpu(min_free_memory_mb=1000) == 1

    @patch('vat.utils.gpu.get_available_gpus')
    def test_respects_exclusion(self, mock_gpus):
        mock_gpus.return_value = [
            _gpu(0, free_mb=2000, used_mb=6000),
            _gpu(1, free_mb=6000, used_mb=2000),
        ]
        assert select_best_gpu(excluded_gpus=[1], min_free_memory_mb=1000) == 0

    @patch('vat.utils.gpu.get_available_gpus')
    def test_returns_none_if_no_candidate(self, mock_gpus):
        mock_gpus.return_value = [_gpu(0, free_mb=500)]
        assert select_best_gpu(min_free_memory_mb=2000) is None

    @patch('vat.utils.gpu.get_available_gpus', side_effect=RuntimeError("no nvidia-smi"))
    def test_returns_none_on_error(self, mock_gpus):
        assert select_best_gpu() is None


class TestCheckGpuFreeMemory:

    @patch('vat.utils.gpu.get_gpu_info')
    def test_enough_memory(self, mock_info):
        mock_info.return_value = _gpu(0, free_mb=8000)
        assert check_gpu_free_memory(0, 4000) is True

    @patch('vat.utils.gpu.get_gpu_info')
    def test_not_enough_memory(self, mock_info):
        mock_info.return_value = _gpu(0, free_mb=1000)
        assert check_gpu_free_memory(0, 4000) is False

    @patch('vat.utils.gpu.get_gpu_info', return_value=None)
    def test_gpu_not_found(self, mock_info):
        assert check_gpu_free_memory(99, 4000) is False


class TestSetCudaVisibleDevices:

    def test_sets_env_var(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        monkeypatch.setattr('vat.utils.gpu._assert_cuda_driver_uninitialized', lambda: None)
        with patch('vat.utils.gpu.get_gpu_info', return_value=_gpu(2, 24207)):
            set_cuda_visible_devices(2)
        import os
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-2"

    def test_none_does_nothing(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "original")
        set_cuda_visible_devices(None)
        import os
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "original"


class TestGetAvailableGpus:

    @patch('vat.utils.gpu.subprocess.run')
    def test_healthy_bulk_query_uses_one_command(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            [], 0, '2, "GPU, quoted name", 24564, 4, 24207, 0, GPU-healthy\n', ''
        )

        gpus = get_available_gpus()

        assert [(gpu.index, gpu.name, gpu.uuid) for gpu in gpus] == [
            (2, "GPU, quoted name", "GPU-healthy")
        ]
        assert mock_run.call_count == 1

    @patch('vat.utils.gpu.subprocess.run')
    def test_failed_card_does_not_hide_healthy_physical_indices(self, mock_run):
        mock_run.side_effect = [
            subprocess.CompletedProcess([], 255, 'GPU 1 handle: Unknown Error\n', ''),
            subprocess.CompletedProcess([], 255,
                'GPU 0: RTX (UUID: GPU-zero)\n'
                'Unable to determine the device handle for GPU 1\n'
                'GPU 2: RTX (UUID: GPU-two)\n', ''),
            subprocess.CompletedProcess([], 0, '0, RTX, 24564, 11592, 12620, 6, GPU-zero\n', ''),
            subprocess.CompletedProcess([], 0, '2, RTX, 24564, 4, 24207, 0, GPU-two\n', ''),
        ]

        gpus = get_available_gpus()

        assert [(gpu.index, gpu.memory_free_mb, gpu.uuid) for gpu in gpus] == [
            (0, 12620, "GPU-zero"), (2, 24207, "GPU-two")
        ]
        assert mock_run.call_args_list[2].args[0][1:3] == ['-i', '0']
        assert mock_run.call_args_list[3].args[0][1:3] == ['-i', '2']

    @patch('vat.utils.gpu.subprocess.run')
    def test_card_failing_after_inventory_is_excluded(self, mock_run):
        mock_run.side_effect = [
            subprocess.CompletedProcess([], 255, 'bulk failure', ''),
            subprocess.CompletedProcess([], 0,
                'GPU 0: RTX (UUID: GPU-zero)\nGPU 2: RTX (UUID: GPU-two)\n', ''),
            subprocess.CompletedProcess([], 255, 'GPU 0 disappeared', ''),
            subprocess.CompletedProcess([], 0, '2, RTX, 24564, 4, 24207, 0, GPU-two\n', ''),
        ]

        assert [gpu.index for gpu in get_available_gpus()] == [2]

    @patch('vat.utils.gpu.subprocess.run')
    def test_timed_out_card_does_not_hide_next_healthy_card(self, mock_run):
        mock_run.side_effect = [
            subprocess.CompletedProcess([], 255, 'bulk failure', ''),
            subprocess.CompletedProcess([], 0,
                'GPU 0: RTX (UUID: GPU-zero)\nGPU 2: RTX (UUID: GPU-two)\n', ''),
            subprocess.TimeoutExpired('nvidia-smi', 10),
            subprocess.CompletedProcess([], 0, '2, RTX, 24564, 4, 24207, 0, GPU-two\n', ''),
        ]
        assert [gpu.index for gpu in get_available_gpus()] == [2]
        assert mock_run.call_count == 4

    @patch('vat.utils.gpu.subprocess.run')
    def test_total_detection_failure_preserves_stdout_diagnostics(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            [], 255, 'Unable to determine the device handle: Unknown Error', ''
        )

        with pytest.raises(RuntimeError, match='Unknown Error'):
            get_available_gpus()

    @patch('vat.utils.gpu.subprocess.run', side_effect=FileNotFoundError)
    def test_missing_binary_fails_without_fabricating_devices(self, mock_run):
        with pytest.raises(RuntimeError, match='nvidia-smi 不可用'):
            get_available_gpus()

    @patch('vat.utils.gpu.subprocess.run', side_effect=subprocess.TimeoutExpired('nvidia-smi', 10))
    def test_query_timeout_fails_fast(self, mock_run):
        with pytest.raises(RuntimeError, match='执行超时'):
            get_available_gpus()

    def test_detection_diagnostics_keep_both_streams(self):
        detail = gpu_module._nvidia_smi_error(
            subprocess.CompletedProcess([], 255, 'broken GPU handle', 'driver diagnostic')
        )

        assert 'broken GPU handle' in detail
        assert 'driver diagnostic' in detail


class TestCudaDeviceIndex:

    @patch('vat.utils.gpu._get_cuda_device_uuids', return_value=['GPU-0', 'GPU-2', 'GPU-3'])
    @patch('vat.utils.gpu.get_gpu_info')
    def test_physical_index_is_mapped_after_failed_card_is_omitted(self, mock_info, mock_uuids):
        mock_info.return_value = _gpu(2, free_mb=24207)

        assert get_cuda_device_index(2) == 1

    @patch('vat.utils.gpu._get_cuda_device_uuids', return_value=['GPU-3', 'GPU-2'])
    @patch('vat.utils.gpu.get_gpu_info')
    def test_reordered_visibility_is_respected(self, mock_info, mock_uuids):
        mock_info.return_value = _gpu(3, free_mb=23665)

        assert get_cuda_device_index(3) == 0

    @patch('vat.utils.gpu._get_cuda_device_uuids', return_value=['GPU-0'])
    @patch('vat.utils.gpu.get_gpu_info')
    def test_invisible_gpu_fails_instead_of_selecting_another_card(self, mock_info, mock_uuids):
        mock_info.return_value = _gpu(2, free_mb=24207)

        with pytest.raises(RuntimeError, match='不在 CUDA 可见设备'):
            get_cuda_device_index(2)

    @patch('vat.utils.gpu.get_gpu_info', return_value=None)
    def test_unhealthy_gpu_fails(self, mock_info):
        with pytest.raises(RuntimeError, match='不存在或不可用'):
            get_cuda_device_index(1)


class TestGpuVisibility:

    @patch('vat.utils.gpu.get_gpu_info')
    def test_physical_gpu_uuid(self, mock_info):
        mock_info.return_value = _gpu(2, 24207)
        assert get_gpu_uuid(2) == 'GPU-2'

    @patch('vat.utils.gpu.get_available_gpus')
    @patch('vat.utils.gpu._get_cuda_device_uuids', return_value=['GPU-3'])
    def test_numeric_mask_uses_cuda_identity_not_physical_token(self, mock_uuids, mock_gpus, monkeypatch):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2')
        mock_gpus.return_value = [_gpu(0, 12620), _gpu(2, 24207), _gpu(3, 23665)]

        assert get_visible_gpu_ids() == [3]

    @patch('vat.utils.gpu.get_available_gpus')
    @patch('vat.utils.gpu._get_cuda_device_uuids', return_value=['GPU-3', 'GPU-2'])
    def test_uuid_mask_preserves_driver_visible_order(self, mock_uuids, mock_gpus, monkeypatch):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-3,GPU-2')
        mock_gpus.return_value = [_gpu(0, 12620), _gpu(2, 24207), _gpu(3, 23665)]

        assert get_visible_gpu_ids() == [3, 2]

    @pytest.mark.parametrize('mask', ['', '-1'])
    @patch('vat.utils.gpu.get_available_gpus')
    def test_disabled_cuda_has_no_visible_gpus(self, mock_gpus, mask, monkeypatch):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)

        assert get_visible_gpu_ids() == []
        mock_gpus.assert_not_called()

    @patch('vat.utils.gpu.get_available_gpus')
    @patch('vat.utils.gpu._get_cuda_device_uuids', return_value=['GPU-0', 'GPU-2', 'GPU-3'])
    def test_unrestricted_visibility_keeps_healthy_physical_ids(self, mock_uuids, mock_gpus, monkeypatch):
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
        mock_gpus.return_value = [_gpu(0, 12620), _gpu(2, 24207), _gpu(3, 23665)]

        assert get_visible_gpu_ids() == [0, 2, 3]

    @patch('vat.utils.gpu.get_visible_gpu_ids', return_value=[2, 3])
    @patch('vat.utils.gpu.get_gpu_uuid', return_value='GPU-2')
    @patch('vat.utils.gpu.resolve_gpu_device', return_value=('cuda', 2))
    def test_subprocess_uses_uuid_and_does_not_mutate_parent(self, mock_resolve, mock_uuid, mock_visible, monkeypatch):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-3,GPU-2')

        env = get_gpu_for_subprocess('cuda:2')

        assert env['CUDA_VISIBLE_DEVICES'] == 'GPU-2'
        import os
        assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-3,GPU-2'

    @patch('vat.utils.gpu.get_visible_gpu_ids', return_value=[3])
    @patch('vat.utils.gpu.resolve_gpu_device', return_value=('cuda', 2))
    def test_subprocess_cannot_widen_parent_visibility(self, mock_resolve, mock_visible, monkeypatch):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-3')

        with pytest.raises(RuntimeError, match='不在父进程'):
            get_gpu_for_subprocess('cuda:2')

    @patch('vat.utils.gpu.get_visible_gpu_ids', return_value=[3])
    @patch('vat.utils.gpu.get_gpu_info')
    def test_explicit_device_cannot_escape_parent_visibility(self, mock_info, mock_visible, monkeypatch):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-3')
        mock_info.return_value = _gpu(2, 24207)

        with pytest.raises(RuntimeError, match='不在父进程'):
            resolve_gpu_device('cuda:2')

    @patch('vat.utils.gpu.get_visible_gpu_ids', return_value=[3])
    @patch('vat.utils.gpu.get_available_gpus')
    def test_auto_selection_ignores_healthier_card_outside_parent_visibility(self, mock_gpus, mock_visible):
        mock_gpus.return_value = [_gpu(2, 24207, 4, 24564), _gpu(3, 23665, 546, 24564)]

        assert select_best_gpu(min_free_memory_mb=8000) == 3

    @patch('vat.utils.gpu.get_visible_gpu_ids', return_value=[0, 1])
    @patch('vat.utils.gpu.get_available_gpus')
    def test_busy_cards_are_waited_for_instead_of_failing(self, mock_gpus, mock_visible, monkeypatch):
        cards = [_gpu(0, 3000, 21000, 24000), _gpu(1, 5000, 19000, 24000)]
        mock_gpus.side_effect = lambda: list(cards)
        pauses = []

        def pause(seconds):
            pauses.append(seconds)
            if len(pauses) == 3:
                cards[1] = _gpu(1, 20000, 4000, 24000)

        monkeypatch.setattr('vat.utils.gpu.time.sleep', pause)
        with pytest.raises(RuntimeError, match='没有满足条件'):
            resolve_gpu_device('auto', min_free_memory_mb=8000)
        assert resolve_gpu_device('auto', min_free_memory_mb=8000, wait_if_busy=True) == ('cuda', 1)
        assert len(pauses) == 3
        # 显存总量就不够的显卡等多久也没用；可以改用处理器时也不等
        with pytest.raises(RuntimeError, match='没有满足条件'):
            resolve_gpu_device('auto', min_free_memory_mb=30000, wait_if_busy=True)
        assert resolve_gpu_device('auto', True, 30000) == ('cpu', None)
        assert len(pauses) == 3


class TestCudaDriverDiscovery:

    @patch('vat.utils.gpu.ctypes.CDLL')
    def test_visibility_change_requires_uninitialized_driver(self, mock_library):
        mock_library.return_value.cuCtxGetCurrent.return_value = 3

        gpu_module._assert_cuda_driver_uninitialized()

    @patch('vat.utils.gpu.ctypes.CDLL')
    def test_visibility_change_refuses_initialized_driver(self, mock_library):
        mock_library.return_value.cuCtxGetCurrent.return_value = 0

        with pytest.raises(RuntimeError, match='不能修改 CUDA_VISIBLE_DEVICES'):
            gpu_module._assert_cuda_driver_uninitialized()

    @patch('vat.utils.gpu.ctypes.CDLL', side_effect=OSError('missing libcuda'))
    def test_missing_cuda_driver_reports_cause(self, mock_library):
        with pytest.raises(RuntimeError, match='missing libcuda'):
            gpu_module._get_cuda_device_uuids()

    @patch('vat.utils.gpu.ctypes.CDLL')
    def test_failed_cuda_initialization_is_not_hidden(self, mock_library):
        mock_library.return_value.cuInit.return_value = 100

        with pytest.raises(RuntimeError, match='cuInit.*error=100'):
            gpu_module._get_cuda_device_uuids()

    @pytest.mark.parametrize('mask, left', [(None, 'GPU-c'), ('0,2', '2'), ('GPU-a,GPU-c', 'GPU-c')])
    def test_one_broken_card_does_not_disable_the_others(self, monkeypatch, mask, left):
        """4090 上实际出现过：一张卡掉线后，两张还能查询的卡也不能用，整机 cuInit 返回 3。"""
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
        if mask:
            monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
        cards = [Mock(uuid='GPU-a'), Mock(uuid='GPU-b'), Mock(uuid='GPU-c')]
        monkeypatch.setattr(gpu_module, 'get_available_gpus', lambda: cards)
        monkeypatch.setattr(gpu_module, 'cuda_usable', lambda card: card in ('GPU-c', '2'))
        driver = Mock()
        driver.cuInit.side_effect = lambda _flags: 0 if os.environ.get('CUDA_VISIBLE_DEVICES') == left else 3
        driver.cuDeviceGetCount.return_value = 0
        monkeypatch.setattr(gpu_module, '_load_cuda_driver', lambda: driver)

        assert gpu_module._get_cuda_device_uuids() == []
        assert os.environ['CUDA_VISIBLE_DEVICES'] == left

    @patch('vat.utils.gpu.ctypes.CDLL')
    def test_driver_uuid_bytes_are_preserved(self, mock_library):
        driver = Mock()
        driver.cuInit.return_value = 0

        def set_count(pointer):
            pointer._obj.value = 1
            return 0

        def set_uuid(buffer, index):
            for offset in range(16):
                buffer[offset] = offset
            return 0

        driver.cuDeviceGetCount.side_effect = set_count
        driver.cuDeviceGetUuid.side_effect = set_uuid
        mock_library.return_value = driver

        assert gpu_module._get_cuda_device_uuids() == [
            'GPU-00010203-0405-0607-0809-0a0b0c0d0e0f'
        ]
