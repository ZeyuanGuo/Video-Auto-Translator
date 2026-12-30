"""查询、启动和结束进程。Linux 与 Windows 的差别都收在这里。"""
import os
import signal
import socket
import subprocess
import sys
import uuid
from functools import lru_cache
from pathlib import Path

WINDOWS = sys.platform == "win32"


@lru_cache(maxsize=1)
def host_id() -> str:
    """区分不同机器和同一台机器上的不同容器：进程号只在同一个范围内有意义。"""
    parts = [socket.gethostname()]
    try:
        parts.append(Path("/proc/sys/kernel/random/boot_id").read_text().strip()[:8])
        parts.append(str(os.stat("/proc/self/ns/pid").st_ino))
    except OSError:
        parts.append(f"{uuid.getnode():x}")
    return "-".join(parts)


def identity(pid: int) -> str:
    """进程的启动标记，进程号被系统重复使用时会不同。进程不存在时返回空字符串。"""
    if sys.platform.startswith("linux"):
        try:
            # 命令名可能含空格和括号，从最后一个右括号之后开始数；第 22 项是启动时间
            return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[19]
        except (OSError, ValueError, IndexError):
            return ""
    import psutil
    try:
        return str(int(psutil.Process(int(pid)).create_time() * 1000))
    except (psutil.Error, ValueError):
        return ""


def is_alive(pid: int) -> bool:
    """进程是否仍在运行；已退出但尚未回收的进程视为结束。"""
    if not pid or pid <= 0:
        return False
    if WINDOWS:
        import psutil
        return psutil.pid_exists(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    if not sys.platform.startswith("linux"):
        return True
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8", errors="replace") as handle:
            status = handle.read()
    except OSError:
        return False
    if "State:\tZ" in status:
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        return False
    return True


def spawn_background(command, *, stdout, env=None, cwd=None) -> subprocess.Popen:
    """启动与当前进程生命周期无关的后台进程，Windows 上不弹出黑色窗口。"""
    options = {"start_new_session": True}
    if WINDOWS:
        options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout,
                            stderr=subprocess.STDOUT, env=env, cwd=cwd, **options)


def terminate_tree(pid: int) -> bool:
    """结束进程和它启动的全部子进程。进程已不存在时返回 False。"""
    if not WINDOWS:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            return True
        except ProcessLookupError:
            return False
    import psutil
    try:
        root = psutil.Process(pid)
        family = root.children(recursive=True) + [root]
    except psutil.NoSuchProcess:
        return False
    for member in family:
        try:
            member.terminate()
        except psutil.Error:
            pass
    return True


def terminate_one(pid: int) -> None:
    """只结束这一个进程。它启动的后台任务继续运行。"""
    if WINDOWS:
        import psutil
        try:
            psutil.Process(pid).terminate()
        except psutil.Error:
            pass
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def terminate_program(folder: Path) -> None:
    """结束从 folder 里启动的其它全部进程，让安装程序可以替换文件。仅 Windows。"""
    import psutil
    folder = Path(folder).resolve()
    me = psutil.Process()
    keep = {me.pid, *(parent.pid for parent in me.parents())}
    targets = []
    for item in psutil.process_iter(["pid", "exe"]):
        executable = item.info["exe"]
        if item.info["pid"] not in keep and executable and folder in Path(executable).resolve().parents:
            targets.append(item)
    for item in targets:
        try:
            item.terminate()
        except psutil.Error:
            pass
    psutil.wait_procs(targets, timeout=10)


def keep_awake() -> None:
    """处理视频期间不让电脑自动睡眠，屏幕仍可关闭。进程结束后自动恢复。"""
    if WINDOWS:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def terminate_self() -> None:
    """让本进程按正常的取消流程结束。独立启动的任务连同子进程一起结束。"""
    if not WINDOWS and os.getpgrp() == os.getpid():
        os.killpg(os.getpgrp(), signal.SIGTERM)
    else:
        os.kill(os.getpid(), signal.SIGTERM)
