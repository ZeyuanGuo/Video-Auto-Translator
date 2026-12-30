"""
GPU 工具模块

提供 GPU 信息获取和自动选择功能。
遵循项目 GPU 原则：
- 默认必须使用 GPU，禁止静默回退 CPU
- 支持自动选择最低显存占用的 GPU
- 支持指定 GPU 或显式使用 CPU
"""

import csv
import ctypes
import io
import os
import re
import subprocess
import uuid
from dataclasses import dataclass
from typing import List, Optional, Literal

from vat.utils.logger import setup_logger

logger = setup_logger("gpu")


@dataclass
class GPUInfo:
    """单个 GPU 的信息"""
    index: int
    name: str
    memory_total_mb: int
    memory_used_mb: int
    memory_free_mb: int
    utilization_percent: int  # GPU 核心利用率
    uuid: str
    
    @property
    def memory_utilization_percent(self) -> float:
        """显存利用率百分比"""
        if self.memory_total_mb == 0:
            return 100.0
        return (self.memory_used_mb / self.memory_total_mb) * 100


def _run_nvidia_smi(arguments: List[str]) -> subprocess.CompletedProcess:
    """Run a bounded NVML query, retaining stdout diagnostics on failure."""
    try:
        return subprocess.run(
            ['nvidia-smi', *arguments],
            capture_output=True,
            text=True,
            check=False,
            timeout=10
        )
    except FileNotFoundError as exc:
        raise RuntimeError("nvidia-smi 不可用，无法检测 GPU") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("nvidia-smi 执行超时") from exc


def _parse_gpu_info(output: str) -> List[GPUInfo]:
    """Parse the nvidia-smi CSV schema, preserving physical GPU identifiers."""
    gpus = []
    for parts in csv.reader(io.StringIO(output), skipinitialspace=True):
        if not parts:
            continue
        try:
            if len(parts) != 7 or not parts[6].startswith("GPU-"):
                raise ValueError("GPU CSV 字段或 UUID 无效")
            gpus.append(GPUInfo(
                index=int(parts[0]),
                name=parts[1],
                memory_total_mb=int(parts[2]),
                memory_used_mb=int(parts[3]),
                memory_free_mb=int(parts[4]),
                utilization_percent=int(parts[5]) if parts[5] else 0,
                uuid=parts[6],
            ))
        except (ValueError, IndexError) as e:
            logger.warning(f"解析 GPU 信息失败: {parts}, 错误: {e}")
    return sorted(gpus, key=lambda g: g.index)


def _nvidia_smi_error(result: subprocess.CompletedProcess) -> str:
    """Keep both output streams because driver errors can use either one."""
    detail = '\n'.join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
    return detail or f"exit={result.returncode}"


def get_available_gpus() -> List[GPUInfo]:
    """Return healthy physical GPUs, isolating per-device NVML failures.

    The bulk query is the normal path. If one broken device interrupts it,
    enumerate the healthy handles and query each physical index separately.
    Raise RuntimeError when detection fails for every device; never use CPU.
    """
    query_arguments = [
        '--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,uuid',
        '--format=csv,noheader,nounits',
    ]
    result = _run_nvidia_smi(query_arguments)
    if result.returncode == 0:
        return _parse_gpu_info(result.stdout)

    detail = _nvidia_smi_error(result)
    logger.warning("GPU 批量查询失败，逐卡检测健康设备: %s", detail)
    inventory = _run_nvidia_smi(['-L'])
    # UUID-based nvidia-smi lookup may enumerate the broken card again, so
    # target the physical numeric indices reported by the inventory instead.
    indices = re.findall(r'^GPU (\d+):.*\(UUID: GPU-[^)]+\)', inventory.stdout, re.MULTILINE)
    gpus = []
    for index in indices:
        try:
            per_gpu = _run_nvidia_smi(['-i', index, *query_arguments])
        except RuntimeError as exc:
            logger.warning("跳过异常 GPU %s: %s", index, exc)
            continue
        if per_gpu.returncode != 0:
            logger.warning(
                "跳过异常 GPU %s: %s", index,
                _nvidia_smi_error(per_gpu),
            )
            continue
        gpus.extend(_parse_gpu_info(per_gpu.stdout))
    if not gpus:
        inventory_detail = _nvidia_smi_error(inventory)
        raise RuntimeError(f"nvidia-smi 无法检测健康 GPU: {detail}; {inventory_detail}")
    return sorted(gpus, key=lambda gpu: gpu.index)


def _get_cuda_device_uuids() -> List[str]:
    """Read CUDA's visible logical order without importing or allocating torch."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        raise RuntimeError(f"无法加载 CUDA 驱动: {exc}") from exc
    driver.cuInit.argtypes = [ctypes.c_uint]
    driver.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    driver.cuDeviceGetUuid.argtypes = [ctypes.c_void_p, ctypes.c_int]

    def check_result(result: int, operation: str) -> None:
        if result != 0:
            raise RuntimeError(f"CUDA 驱动调用 {operation} 失败: error={result}")

    check_result(driver.cuInit(0), "cuInit")
    count = ctypes.c_int()
    check_result(driver.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
    device_uuids = []
    for index in range(count.value):
        device_uuid = (ctypes.c_ubyte * 16)()
        check_result(driver.cuDeviceGetUuid(device_uuid, index), "cuDeviceGetUuid")
        device_uuids.append("GPU-" + str(uuid.UUID(bytes=bytes(device_uuid))))
    return device_uuids


def get_cuda_device_index(gpu_id: int) -> int:
    """Map a physical nvidia-smi index to the current CUDA logical index.

    CUDA can omit failed cards and reorder or restrict healthy cards. UUID is
    the identity boundary; a physical numeric index is not a CUDA ordinal.
    Raise when the selected device is unhealthy or not visible to CUDA.
    """
    gpu_uuid = get_gpu_uuid(gpu_id)
    visible_uuids = _get_cuda_device_uuids()
    try:
        return visible_uuids.index(gpu_uuid)
    except ValueError as exc:
        raise RuntimeError(
            f"GPU {gpu_id} ({gpu_uuid}) 不在 CUDA 可见设备中: {visible_uuids}"
        ) from exc


def get_gpu_uuid(gpu_id: int) -> str:
    """Return the stable UUID for a healthy physical GPU, or fail fast."""
    gpu = get_gpu_info(gpu_id)
    if gpu is None:
        raise RuntimeError(f"指定的 GPU {gpu_id} 不存在或不可用")
    return gpu.uuid


def get_visible_gpu_ids() -> List[int]:
    """Return healthy physical GPU IDs allowed by CUDA's current visibility.

    Numeric masks address CUDA ordinals, not nvidia-smi indices. Resolve the
    visible driver UUIDs instead of interpreting mask tokens as physical IDs.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return []
    gpus = get_available_gpus()
    physical_ids = {gpu.uuid: gpu.index for gpu in gpus}
    visible_uuids = _get_cuda_device_uuids()
    try:
        return [physical_ids[device_uuid] for device_uuid in visible_uuids]
    except KeyError as exc:
        raise RuntimeError(f"CUDA 可见设备无法对应到健康物理 GPU: {exc.args[0]}") from exc


def get_gpu_info(gpu_id: int) -> Optional[GPUInfo]:
    """
    获取指定 GPU 的信息
    
    Args:
        gpu_id: GPU 索引
        
    Returns:
        GPUInfo 或 None（如果 GPU 不存在）
    """
    gpus = get_available_gpus()
    for gpu in gpus:
        if gpu.index == gpu_id:
            return gpu
    return None


def select_best_gpu(
    excluded_gpus: Optional[List[int]] = None,
    min_free_memory_mb: int = 2000
) -> Optional[int]:
    """
    选择最佳 GPU（显存利用率最低）
    
    Args:
        excluded_gpus: 排除的 GPU 索引列表
        min_free_memory_mb: 最小空闲显存要求 (MB)
        
    Returns:
        最佳 GPU 索引，如果没有满足条件的 GPU 则返回 None
    """
    excluded = set(excluded_gpus or [])
    
    try:
        gpus = get_available_gpus()
        visible_ids = set(get_visible_gpu_ids())
    except RuntimeError as e:
        logger.error(f"无法获取 GPU 信息: {e}")
        return None
    
    # 过滤满足条件的 GPU
    candidates = [
        gpu for gpu in gpus
        if gpu.index not in excluded
        and gpu.index in visible_ids
        and gpu.memory_free_mb >= min_free_memory_mb
    ]
    
    if not candidates:
        logger.warning(
            f"没有满足条件的 GPU (排除: {excluded}, 最小空闲显存: {min_free_memory_mb}MB)"
        )
        return None
    
    # 按显存利用率排序，选择最低的
    best = min(candidates, key=lambda g: g.memory_utilization_percent)
    logger.info(
        f"自动选择 GPU {best.index} ({best.name}), "
        f"显存占用: {best.memory_utilization_percent:.1f}%, "
        f"空闲: {best.memory_free_mb}MB"
    )
    return best.index


def is_cuda_available() -> bool:
    """检查 CUDA 是否可用"""
    try:
        gpus = get_available_gpus()
        return len(gpus) > 0
    except RuntimeError:
        return False


# GPU 设备标识符类型
GPUDevice = Literal["auto", "cpu"] | str  # "auto", "cpu", "cuda:0", "cuda:1", etc.


def resolve_gpu_device(
    device: GPUDevice,
    allow_cpu_fallback: bool = False,
    min_free_memory_mb: int = 2000
) -> tuple[str, Optional[int]]:
    """
    解析 GPU 设备标识符，返回实际使用的设备
    
    Args:
        device: GPU 设备标识符
            - "auto": 自动选择最低显存占用的 GPU
            - "cpu": 显式使用 CPU
            - "cuda:N": 使用指定 GPU
        allow_cpu_fallback: 是否允许 CPU 回退（默认 False，遵循 GPU 原则）
        min_free_memory_mb: 自动选择时的最小空闲显存要求
        
    Returns:
        (device_str, gpu_id) 元组
        - device_str: 用于 PyTorch 的设备字符串 ("cuda" 或 "cpu")
        - gpu_id: GPU 索引（如果使用 GPU），否则为 None
        
    Raises:
        RuntimeError: 如果无法获取 GPU 且不允许 CPU 回退
    """
    device = device.lower().strip()
    
    # 显式 CPU
    if device == "cpu":
        logger.info("显式使用 CPU 模式")
        return ("cpu", None)
    
    # 自动选择
    if device == "auto":
        gpu_id = select_best_gpu(min_free_memory_mb=min_free_memory_mb)
        if gpu_id is not None:
            return ("cuda", gpu_id)
        
        # 没有可用 GPU
        if allow_cpu_fallback:
            logger.warning("WARNING: 没有可用 GPU，回退到 CPU 模式")
            return ("cpu", None)
        else:
            raise RuntimeError(
                "GPU 自动选择失败：没有满足条件的 GPU。"
                "按 GPU 原则禁止 CPU 回退。"
                "如需使用 CPU，请显式指定 --cpu 参数。"
            )
    
    # 指定 GPU (cuda:N 格式)
    if device.startswith("cuda:"):
        try:
            gpu_id = int(device.split(":")[1])
        except (IndexError, ValueError):
            raise ValueError(f"无效的 GPU 设备格式: {device}，应为 cuda:N")
        
        # 验证 GPU 存在
        gpu_info = get_gpu_info(gpu_id)
        if gpu_info is None:
            available = get_available_gpus()
            available_ids = [g.index for g in available]
            raise RuntimeError(
                f"指定的 GPU {gpu_id} 不存在。可用 GPU: {available_ids}"
            )
        if "CUDA_VISIBLE_DEVICES" in os.environ and gpu_id not in get_visible_gpu_ids():
            raise RuntimeError(f"指定的 GPU {gpu_id} 不在父进程 CUDA 可见设备中")
        
        logger.info(
            f"使用指定 GPU {gpu_id} ({gpu_info.name}), "
            f"显存占用: {gpu_info.memory_utilization_percent:.1f}%"
        )
        return ("cuda", gpu_id)
    
    # 纯数字（兼容旧格式）
    if device.isdigit():
        gpu_id = int(device)
        gpu_info = get_gpu_info(gpu_id)
        if gpu_info is None:
            raise RuntimeError(f"指定的 GPU {gpu_id} 不存在")
        if "CUDA_VISIBLE_DEVICES" in os.environ and gpu_id not in get_visible_gpu_ids():
            raise RuntimeError(f"指定的 GPU {gpu_id} 不在父进程 CUDA 可见设备中")
        return ("cuda", gpu_id)
    
    raise ValueError(
        f"无效的设备标识符: {device}。"
        "支持的格式: 'auto', 'cpu', 'cuda:N', 或纯数字"
    )


def set_cuda_visible_devices(gpu_id: Optional[int]) -> None:
    """
    设置 CUDA_VISIBLE_DEVICES 环境变量
    
    只能在 CUDA 驱动初始化前调用；初始化后修改掩码会造成错误选卡。
    
    Args:
        gpu_id: GPU 索引，None 表示不设置
    """
    if gpu_id is not None:
        gpu_uuid = get_gpu_uuid(gpu_id)
        _assert_cuda_driver_uninitialized()
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        logger.debug(f"设置 CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")


def _assert_cuda_driver_uninitialized() -> None:
    """Refuse masks that the already-initialized CUDA driver would ignore."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        raise RuntimeError(f"无法加载 CUDA 驱动: {exc}") from exc
    driver.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    context = ctypes.c_void_p()
    result = driver.cuCtxGetCurrent(ctypes.byref(context))
    if result != 3:  # CUDA_ERROR_NOT_INITIALIZED
        raise RuntimeError(
            "CUDA 驱动已经初始化或状态异常，不能修改 CUDA_VISIBLE_DEVICES。"
            f"请使用新的子进程建立 UUID 掩码: error={result}"
        )


def get_gpu_for_subprocess(
    device: GPUDevice,
    allow_cpu_fallback: bool = False
) -> dict:
    """
    获取用于启动子进程的 GPU 环境配置
    
    用于 ASR 和 Embed 等需要单独进程的 GPU 密集型任务。
    
    Args:
        device: GPU 设备标识符
        allow_cpu_fallback: 是否允许 CPU 回退
        
    Returns:
        包含环境变量的字典，可用于 subprocess.run() 的 env 参数
    """
    device_str, gpu_id = resolve_gpu_device(
        device,
        allow_cpu_fallback=allow_cpu_fallback
    )
    
    env = os.environ.copy()
    
    if gpu_id is not None:
        if "CUDA_VISIBLE_DEVICES" in os.environ and gpu_id not in get_visible_gpu_ids():
            raise RuntimeError(f"子进程 GPU {gpu_id} 不在父进程 CUDA 可见设备中")
        env["CUDA_VISIBLE_DEVICES"] = get_gpu_uuid(gpu_id)
    elif device_str == "cpu":
        # CPU 模式：设置为空字符串禁用 GPU
        env["CUDA_VISIBLE_DEVICES"] = ""
    
    return env


def check_gpu_free_memory(gpu_id: int, min_free_memory_mb: int) -> bool:
    """
    检查指定 GPU 的空闲显存是否满足最低要求
    
    用于多进程/多 worker 场景下，在加载模型或处理任务前检查显存。
    通过 nvidia-smi 查询（不受 CUDA_VISIBLE_DEVICES 影响），反映物理 GPU 的真实状态。
    
    Args:
        gpu_id: 物理 GPU 索引（nvidia-smi 中的 index）
        min_free_memory_mb: 最低空闲显存要求 (MB)
        
    Returns:
        True 如果空闲显存 >= min_free_memory_mb，否则 False
    """
    try:
        gpu_info = get_gpu_info(gpu_id)
        if gpu_info is None:
            logger.warning(f"GPU {gpu_id} 不存在，无法检查显存")
            return False
        
        has_enough = gpu_info.memory_free_mb >= min_free_memory_mb
        if not has_enough:
            logger.debug(
                f"GPU {gpu_id} 显存不足: 空闲 {gpu_info.memory_free_mb}MB < 要求 {min_free_memory_mb}MB"
            )
        return has_enough
    except RuntimeError as e:
        logger.warning(f"检查 GPU {gpu_id} 显存失败: {e}")
        return False


def log_gpu_status():
    """打印所有 GPU 的状态信息（用于调试）"""
    try:
        gpus = get_available_gpus()
        logger.info(f"检测到 {len(gpus)} 个 GPU:")
        for gpu in gpus:
            logger.info(
                f"  GPU {gpu.index}: {gpu.name}, "
                f"显存: {gpu.memory_used_mb}/{gpu.memory_total_mb}MB "
                f"({gpu.memory_utilization_percent:.1f}%), "
                f"核心利用率: {gpu.utilization_percent}%"
            )
    except RuntimeError as e:
        logger.error(f"无法获取 GPU 状态: {e}")
