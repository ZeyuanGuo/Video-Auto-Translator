"""家用版的准备与自动修复：检查电脑、下载缺的东西、实际试跑，再把结果写进设置。

整个过程不需要使用者做选择。每一步先看能不能用，不能用就补齐或换一种方式：显卡试跑
不通过就补显卡组件，仍不行就改用处理器和较小的模型。显卡只是让速度更快：和它有关的任何
一步没有成功，都先用处理器把准备做完，并说明怎样再启用显卡。
"""

import json
import shutil
import threading
import time
import zipfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from ..utils import hardware
from ..utils.downloads import DownloadCancelled, DownloadError, NetworkProblem, NotEnoughSpace, damaged_files
from ..utils.logger import setup_logger
from .components import GpuComponents, download_model, model_files, model_ready
from .home_config import record_path, update_settings

logger = setup_logger("environment")

_MIN_FREE_BYTES = 3 * 1024 ** 3
_GPU_COMPONENTS_BYTES = 2 * 1024 ** 3  # 下载包和解压出来的文件会同时存在
_TRY_AGAIN = "点“检查并修复”，就能用上显卡"
_AUTO_RETRY_SEC = 120  # 因为网络没有准备好时，隔这么久自动再试


@dataclass
class Step:
    key: str
    title: str
    state: str = "waiting"  # waiting、working、done、skipped、failed
    message: str = ""
    percent: Optional[int] = None


_AFTER = "，"  # 已下载多少，后面跟着对剩余时间的估计；失败时只留下前半句


class _Progress:
    """把下载字节数换算成百分比和剩余时间。剩余时间按最近半分钟的速度算，换到更快的线路后马上变准。"""

    def __init__(self, step: Step):
        self.step = step
        self._recent: Deque[Tuple[float, int]] = deque()

    def __call__(self, done: int, total: int) -> None:
        now = time.monotonic()
        if not self._recent or now - self._recent[-1][0] >= 1:
            self._recent.append((now, done))
        while now - self._recent[0][0] > 30:
            self._recent.popleft()
        self.step.percent = int(done * 100 / total) if total else 0
        text = f"已下载 {done / 1024 ** 2:.0f} / {total / 1024 ** 2:.0f} MB"
        started, first = self._recent[0]
        if now - started > 5 and done > first and done < total:
            minutes = (total - done) * (now - started) / (done - first) / 60
            text += (_AFTER + "马上就好" if minutes < 1.5 else f"{_AFTER}大约还要 {round(minutes)} 分钟" if minutes < 90
                     else _AFTER + "现在网速比较慢，可以先去做别的事，下载会一直继续")
        self.step.message = text

    def notify(self, text: str) -> None:
        """临时情况，例如正在重新连接。恢复下载后会被新的进度替换。"""
        self._recent.clear()
        self.step.message = text


class Environment:
    """一个数据目录对应一个实例。start() 在后台线程里完成全部准备。"""

    def __init__(self, data_dir: Path, config_path: Path, models_dir: Path):
        self.data_dir = Path(data_dir)
        self.config_path = Path(config_path)
        self.models_dir = Path(models_dir)
        self.gpu_components = GpuComponents(self.data_dir / "components" / "gpu")
        self.gpu_components.activate()
        self._record_path = record_path(self.data_dir)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._waiting = False  # 因为网络没有准备好，在等下一次自动重试
        self._wake = threading.Event()
        self._repair_next = False
        self._cancel = threading.Event()
        self._without_gpu = threading.Event()  # 使用者不想等显卡组件
        self._checked_models: Set[str] = set()  # 这一轮已经核对过内容的模型
        self._gpu_names: Optional[List[str]] = None
        self.steps: List[Step] = []
        self.error = ""
        self.summary = ""
        self._gpu_problem = ""  # 有显卡却用不上的原因，和怎样再启用

    # ---- 状态 ----

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._waiting

    def ready(self) -> bool:
        """上次准备的结果是否仍然有效：模型完整，显卡没有换过。"""
        if self.running:
            return False
        record = self._record()
        return bool(record) and model_ready(record.get("model", ""), self.models_dir) \
            and record.get("gpus") == self._gpus() \
            and (not record.get("needs_components") or self.gpu_components.installed)

    def snapshot(self) -> Dict[str, Any]:
        ready = self.ready()
        return {
            "ready": ready,
            "running": self.running,
            "error": self.error,
            "summary": self._record().get("summary", "") if ready else "",
            "steps": [vars(step) for step in self.steps],
        }

    def _record(self) -> Dict[str, Any]:
        try:
            return json.loads(self._record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _gpus(self, refresh: bool = False) -> List[str]:
        if self._gpu_names is None or refresh:
            self._gpu_names = sorted(f"{gpu.name} {gpu.memory_total_mb}" for gpu in hardware.nvidia_gpus())
        return self._gpu_names

    # ---- 准备 ----

    def start(self, repair: bool = False) -> None:
        """开始准备；已经在进行时不重复开始。repair 为真时重新核对每一项。"""
        with self._lock:
            if self.running or (not repair and self.ready()):
                return
            self._reset()
            self._without_gpu.clear()
            if self._waiting:  # 不等了，现在就试
                self._waiting, self._repair_next = False, repair
                self._wake.set()
                return
            self._thread = threading.Thread(target=self._run, args=(repair,), daemon=True, name="prepare")
            self._thread.start()

    def _reset(self) -> None:
        self.steps, self.error = [], ""
        self._wake.clear()
        self._cancel.clear()
        self._checked_models.clear()

    def use_processor_now(self) -> None:
        """不等显卡组件了，先用处理器。已经下载的部分留着，以后可以接着下。"""
        self._without_gpu.set()

    def stop(self) -> None:
        self._cancel.set()
        self._wake.set()
        if self._thread:
            self._thread.join(15)

    def _run(self, repair: bool) -> None:
        while self._attempt(repair):
            self._wake.wait(_AUTO_RETRY_SEC)
            with self._lock:
                self._wake.clear()
                if self._cancel.is_set():
                    self._waiting = False
                    return
                if self._waiting:  # 时间到了，没有人点“重试”：要不要核对、用不用显卡都和上次一样
                    self._reset()
                    self._waiting = False
                else:
                    repair = self._repair_next

    def _attempt(self, repair: bool) -> bool:
        """准备一次。返回要不要过一会儿自动再试。"""
        try_later = False
        try:
            self._prepare(repair)
        except DownloadCancelled:
            self.error = "已停止。"
        except NetworkProblem as exc:
            try_later = True
            self.error = f"{exc}过两分钟会自动再试，也可以现在点“重试”。已下载的部分会保留。"
        except DownloadError as exc:
            self.error = str(exc)
        except OSError:
            logger.exception("准备过程中读写文件失败")
            self.error = "有文件写不进去，可能是磁盘满了，或者被杀毒软件拦住了。请检查一下，然后点“重试”。"
        except Exception:
            logger.exception("准备失败")
            self.error = "准备过程中出了意外。请点“重试”；仍然不行，请重新运行安装程序，视频和设置都会保留。"
        if self.error:
            for step in self.steps:
                if step.state == "working":
                    step.state = "failed"
                    if step.percent is not None:
                        step.message = step.message.split(_AFTER)[0]
        self._waiting = try_later
        return try_later

    def _step(self, key: str, title: str, message: str = "") -> Step:
        for step in self.steps:
            if step.state == "working":
                step.state, step.percent = "done", None
        step = Step(key, title, "working", message)
        self.steps.append(step)
        return step

    def _prepare(self, repair: bool) -> None:
        step = self._step("computer", "检查电脑")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            raise DownloadError("程序文件不完整。请重新运行安装程序，视频和设置都会保留。")
        if shutil.disk_usage(self.data_dir).free < _MIN_FREE_BYTES:
            raise DownloadError(f"磁盘空间不够，{self.data_dir.anchor} 至少要留出 3 GB。请清理一些文件后点“重试”。")
        if repair:
            self._record_path.unlink(missing_ok=True)
        gpus = self._gpus(refresh=True)
        step.message = f"发现显卡 {gpus[0].rsplit(' ', 1)[0]}" if gpus else "没有可用的 NVIDIA 显卡，用处理器识别"

        self._gpu_problem = ""
        plan = self._try_gpu(repair) if gpus else None
        if plan is None:
            plan = self._use_processor(repair)
        model, device, compute_type, summary = plan
        update_settings(self.config_path, {
            "asr.model": model, "asr.device": device, "asr.compute_type": compute_type,
        })
        self._record_path.write_text(json.dumps({
            "model": model, "gpus": gpus, "summary": summary,
            "needs_components": device != "cpu" and self.gpu_components.installed,
        }, ensure_ascii=False), encoding="utf-8")
        for step in self.steps:
            if step.state == "working":
                step.state, step.percent = "done", None
        logger.info("准备完成: %s %s %s", model, device, compute_type)

    def _try_gpu(self, repair: bool):
        """返回显卡的运行方式；显卡用不上时把原因写进 _gpu_problem 并返回 None。"""
        model = hardware.recommended_whisper_model(True)
        summary = "用显卡识别，速度快"
        try:
            self._download_model(model, repair)
        except DownloadCancelled:
            raise
        except DownloadError as exc:
            # 大模型暂时下不来：小模型已经有了，或者只是磁盘装不下大的，就先用小的
            if model == "small" or not (model_ready("small", self.models_dir) or isinstance(exc, NotEnoughSpace)):
                raise
            logger.warning("大模型没有下载成功，先用小模型: %s", exc)
            self._skip("没有下载成功，先用小一些的模型")
            model = "small"
            summary = "用显卡识别，速度快。更准的大模型还没有下载好，磁盘和网络都没有问题时点“检查并修复”，会接着下载"
            self._download_model(model, repair)

        self._step("trial", "试用显卡", "第一次试用需要一两分钟")
        compute_type = hardware.try_asr(str(self.models_dir / model), "cuda")
        if compute_type is None and not (self.gpu_components.intact() if repair else self.gpu_components.installed):
            self._skip("还缺少显卡组件")
            if not self._install_gpu_components():
                return None
            self._step("trial", "再次试用显卡", "第一次试用需要一两分钟")
            compute_type = hardware.try_asr(str(self.models_dir / model), "cuda")
        if compute_type is None and self._replace_damaged(model):
            self._step("trial", "再次试用显卡", "第一次试用需要一两分钟")
            compute_type = hardware.try_asr(str(self.models_dir / model), "cuda")
        if compute_type is None:
            self._skip("显卡暂时用不了")
            self._gpu_problem = f"显卡暂时用不了，已改用处理器识别，会慢一些。更新显卡驱动后{_TRY_AGAIN}"
            return None
        return model, "auto", compute_type, summary

    def _install_gpu_components(self) -> bool:
        if shutil.disk_usage(self.data_dir).free < _GPU_COMPONENTS_BYTES:
            self._gpu_problem = f"磁盘空间不够装显卡组件，先用处理器识别，会慢一些。清理出 3 GB 后{_TRY_AGAIN}"
            return False
        step = self._step("gpu", "下载显卡组件", "有了它，识别速度能快好几倍")
        try:
            if self._without_gpu.is_set():  # 自动再试时，之前已经选过不等了
                raise DownloadCancelled("先用处理器")
            progress = _Progress(step)
            self.gpu_components.install(
                progress, lambda: self._cancel.is_set() or self._without_gpu.is_set(), progress.notify)
        except DownloadCancelled:
            if self._cancel.is_set():
                raise
            self._skip("以后再装")
            self._gpu_problem = f"先用处理器识别，会慢一些。有空时{_TRY_AGAIN}，已下载的部分会保留"
            return False
        except DownloadError as exc:
            logger.warning("显卡组件没有下载成功: %s", exc)
            self._skip("没有下载成功")
            self._gpu_problem = f"显卡组件没有下载成功，先用处理器识别，会慢一些。网络好的时候{_TRY_AGAIN}，已下载的部分会保留"
            return False
        except (OSError, zipfile.BadZipFile) as exc:
            logger.warning("显卡组件没有装好: %s", exc)
            self._skip("没有装好")
            self._gpu_problem = ("显卡组件没有装好，可能是磁盘满了，或者被杀毒软件拦住了。先用处理器识别，会慢一些。"
                                 f"处理好以后{_TRY_AGAIN}")
            return False
        self.gpu_components.activate()
        return True

    def _use_processor(self, repair: bool):
        self._download_model("small", repair)
        self._step("trial", "试运行", "改用处理器" if self._gpu_problem else "")
        works = hardware.try_asr(str(self.models_dir / "small"), "cpu")
        if works is None and self._replace_damaged("small"):
            self._step("trial", "再次试运行")
            works = hardware.try_asr(str(self.models_dir / "small"), "cpu")
        if works is None:
            raise DownloadError("识别程序在这台电脑上运行不起来。请点“检查并修复”；还是不行，请重新运行安装程序，视频和设置都会保留。")
        return "small", "cpu", works, self._gpu_problem or "用处理器识别，长视频需要多等一会儿"

    def _skip(self, message: str) -> None:
        """当前这一步没有做成，但不影响继续准备。"""
        self.steps[-1].state, self.steps[-1].percent, self.steps[-1].message = "skipped", None, message

    def _download_model(self, name: str, repair: bool) -> None:
        step = self._step("model", "下载语音识别模型", "它负责把视频里的声音变成文字")
        if repair:
            self._remove_damaged(name)
        progress = _Progress(step)
        download_model(name, self.models_dir, progress, self._cancel.is_set, progress.notify)

    def _replace_damaged(self, name: str) -> bool:
        """试跑不通过时核对模型内容，坏了就重新下载。返回是否换过文件。"""
        if not self._remove_damaged(name):
            return False
        self._skip("模型文件损坏，重新下载")
        self._download_model(name, repair=False)
        return True

    def _remove_damaged(self, name: str) -> bool:
        """删掉大小正确但内容损坏的模型文件。每一轮准备只核对一次。"""
        if name in self._checked_models:
            return False
        self._checked_models.add(name)
        damaged = damaged_files(model_files(name), self.models_dir / name)
        for path in damaged:
            logger.warning("模型文件损坏，重新下载: %s", path)
            path.unlink(missing_ok=True)
        return bool(damaged)
