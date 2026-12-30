"""这台机器能用什么：显卡、识别模型、计算精度，以及用不了时依次换成什么。

所有自动回退都由配置 gpu.allow_cpu_fallback 决定。为 false 时只按配置里写的那一种
方式运行，失败就报错；为 true 时按这里给出的顺序往下换，直到能跑为止。
"""

import os
import subprocess
import sys
from dataclasses import dataclass
from typing import List, Optional

from .gpu import GPUInfo, get_available_gpus, get_visible_gpu_ids
from .logger import setup_logger

logger = setup_logger("hardware")

# large-v3-turbo 以 int8_float16 运行约占 2 GB 显存，float16 约 3 GB；再给桌面和其它程序留一些
TURBO_MIN_MEMORY_MB = 3500

GPU_COMPUTE_TYPES = ("float16", "int8_float16", "int8")
CPU_COMPUTE_TYPE = "int8"


@dataclass(frozen=True)
class AsrPlan:
    """一种运行识别模型的方式。"""
    device: str  # "cuda" 或 "cpu"
    compute_type: str

    def __str__(self) -> str:
        return f"{'显卡' if self.device == 'cuda' else '处理器'}（{self.compute_type}）"


def nvidia_gpus() -> List[GPUInfo]:
    """列出能用的 NVIDIA 显卡，空闲显存多的在前。

    没有显卡、没有装驱动或禁止使用显卡时返回空列表；有的卡坏了时跳过它，其余照用。
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1"):
        return []
    try:
        usable = set(get_visible_gpu_ids())
        gpus = [gpu for gpu in get_available_gpus() if gpu.index in usable]
        return sorted(gpus, key=lambda gpu: -gpu.memory_free_mb)
    except RuntimeError as exc:
        logger.debug("没有可用的 NVIDIA 显卡: %s", exc)
        return []


def recommended_whisper_model(gpu_usable: bool, gpus: Optional[List[GPUInfo]] = None) -> str:
    """按显卡情况推荐识别模型：显卡能用且显存够就用更准的，否则用处理器跑得动的。"""
    if not gpu_usable:
        return "small"
    gpus = nvidia_gpus() if gpus is None else gpus
    enough = any(gpu.memory_total_mb >= TURBO_MIN_MEMORY_MB for gpu in gpus)
    return "large-v3-turbo" if enough else "small"


def asr_plans(device: str, compute_type: str, allow_fallback: bool) -> List[AsrPlan]:
    """给出识别模型的运行方式，按优先顺序排列。第一项就是配置要求的方式。"""
    if not allow_fallback:
        return [AsrPlan(device, compute_type)]
    plans = []
    if device == "cuda":
        start = GPU_COMPUTE_TYPES.index(compute_type) + 1 if compute_type in GPU_COMPUTE_TYPES else 0
        supported = _supported_compute_types("cuda")
        plans.append(AsrPlan("cuda", compute_type))
        plans += [AsrPlan("cuda", item) for item in GPU_COMPUTE_TYPES[start:]]
        # 查不到支持情况时不筛选，让加载时的报错来决定
        plans = [plan for plan in plans if not supported or plan.compute_type in supported]
    plans.append(AsrPlan("cpu", CPU_COMPUTE_TYPE))
    return plans


def _supported_compute_types(device: str) -> set:
    try:
        import ctranslate2
        return set(ctranslate2.get_supported_compute_types(device))
    except Exception as exc:  # 驱动缺失、版本不符等情况下 ctranslate2 会抛出不同类型的异常
        logger.debug("查不到 %s 支持的计算精度: %s", device, exc)
        return set()


# 在独立进程里真跑一小段识别。显卡组件缺文件时整个进程会直接退出，放在独立进程里才不会
# 带走网页服务；Windows 上还要关掉“程序已停止工作”和缺少 DLL 的弹窗。
_TRIAL = """
import os, sys
if os.name == "nt":
    import ctypes
    ctypes.windll.kernel32.SetErrorMode(0x8003)
import numpy
from faster_whisper import WhisperModel
model = WhisperModel(sys.argv[1], device=sys.argv[2], compute_type=sys.argv[3])
segments, _ = model.transcribe(numpy.zeros(16000 * 2, dtype="float32"), language="en", beam_size=1)
list(segments)
print("ok")
"""


def try_asr(model_dir: str, device: str, timeout: int = 180) -> Optional[str]:
    """在 device（"cuda" 或 "cpu"）上试跑一次识别，返回可用的计算精度，不能用时返回 None。

    有几张显卡时用空闲显存最多的那张试，和正式处理时的选法一致。
    """
    env = dict(os.environ)
    gpus = nvidia_gpus() if device == "cuda" else []
    if gpus:
        env["CUDA_VISIBLE_DEVICES"] = gpus[0].uuid
    for compute_type in GPU_COMPUTE_TYPES if device == "cuda" else (CPU_COMPUTE_TYPE,):
        try:
            result = subprocess.run(
                [sys.executable, "-c", _TRIAL, str(model_dir), device, compute_type],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("试跑没有完成: %s", exc)
            return None
        if result.returncode == 0 and result.stdout.strip().endswith("ok"):
            return compute_type
        problem = (result.stderr or "")[-400:].strip()
        logger.info("%s 以 %s 试跑失败: %s", device, compute_type, problem)
        if not any(hint in problem.lower() for hint in ("out of memory", "compute type")):
            return None  # 缺组件或驱动不合适，换精度也没有用
    return None
