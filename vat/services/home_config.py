"""家用版的设置文件：生成、读取、修改和恢复。

设置由程序自己维护，使用者只在网页上点选，不需要打开这个文件。每次修改前先确认新内容能被
程序读懂，再整体替换，并留一份上一次能用的副本；读不懂时自动换回副本。
"""

import os
import shutil
import threading
from pathlib import Path
from typing import Any, Dict

import yaml

from .. import db_engine
from ..config import Config, build_starter_config
from ..utils.logger import setup_logger

logger = setup_logger("home_config")

DEFAULT_PORT = 8094
_update_lock = threading.Lock()  # 后台准备和网页上的保存可能同时发生


def build_home_config(data_dir: Path) -> Dict[str, Any]:
    """家用版的初始设置：全部放在 data_dir 下，按个人电脑的条件选择参数。"""
    data_dir = Path(data_dir).absolute()
    config = build_starter_config()
    config["storage"].update(
        work_dir=str(data_dir / "work"),
        output_dir=str(data_dir / "videos"),
        database_path=str(data_dir / "database.db"),
        models_dir=str(data_dir / "models"),
        cache_dir=str(data_dir / "cache"),
        # 相对路径按程序目录解析，升级后换了安装位置也能找到
        resource_dir="vat/resources",
        fonts_dir="vat/resources/fonts",
        subtitle_style_dir="vat/resources/subtitle_style",
    )
    config["web"] = {"host": "127.0.0.1", "port": DEFAULT_PORT, "easy_mode": True}
    config["gpu"].update(device="auto", allow_cpu_fallback=True, min_free_memory_mb=1500)

    # 识别：模型和计算方式由“准备”页按电脑情况填写；语言留空表示自动判断
    config["asr"].update(
        model="small", device="cpu", compute_type="int8", language="", chunk_concurrency=1,
        # 家用视频多为访谈、课程，跳过没有人声的部分能避免小模型在静音处编造字幕
        vad_filter=True, vad_threshold=0.35, vad_min_silence_duration_ms=500, vad_speech_pad_ms=400,
    )
    config["asr"]["split"].update(model="", chunk_concurrency=1)

    # 翻译：只用一个服务，密钥填好前不翻译
    config["llm"].update(api_key="", base_url="", model="", request_timeout=300)
    config["translator"]["source_language"] = ""
    config["translator"]["llm"].update(model="", enable_reflect=False, batch_size=30, thread_num=2)
    config["translator"]["llm"]["optimize"].update(enable=False, batch_size=30, thread_num=2)

    # 成片：H.264 + AAC 的 mp4 在手机、微信和各种播放器里都能直接播放
    config["embedder"].update(
        video_codec="h264", audio_codec="aac", output_container="mp4", embed_mode="hard", crf=23,
        max_nvenc_sessions_per_gpu=2,
    )
    return config


def _is_valid(path: Path) -> bool:
    try:
        Config.from_yaml(str(path))
        return True
    except Exception as exc:  # 损坏的文件可能在任何一层出错
        logger.warning("设置文件 %s 读不出来: %s: %s", path.name, type(exc).__name__, exc)
        return False


def _backup(path: Path) -> Path:
    return path.with_name(path.name + ".bak")


def _read(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as stream:  # 读完就关：Windows 上打开着的文件不能改名
        return yaml.safe_load(stream)


def _write(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".new")
    with open(temporary, "w", encoding="utf-8") as stream:
        yaml.safe_dump(data, stream, allow_unicode=True, sort_keys=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(temporary, 0o600)  # 里面有翻译服务的密钥
    if not _is_valid(temporary):
        temporary.unlink()
        raise ValueError("新的设置无法使用，没有保存")
    if path.exists() and _is_valid(path):
        shutil.copy2(path, _backup(path))
    os.replace(temporary, path)


def ensure_home_config(data_dir: Path) -> str:
    """确保 data_dir 下有能用的设置文件。返回 "ok"、"created" 或 "restored"。"""
    path = config_path(data_dir)
    if path.exists() and _is_valid(path):
        if not _backup(path).exists():
            shutil.copy2(path, _backup(path))
        return "ok"
    existed = path.exists()
    if existed:
        os.replace(path, path.with_name("config-损坏.yaml"))
    backup = _backup(path)
    if backup.exists() and _is_valid(backup):
        _write(path, _read(backup))
        logger.warning("设置文件损坏，已恢复上一次能用的设置")
        return "restored"
    _write(path, build_home_config(data_dir))
    record_path(data_dir).unlink(missing_ok=True)  # 模型和运行方式回到了初始值，要重新准备
    _write(path, _read(path))  # 立即留一份副本，第一次损坏时也能恢复
    return "restored" if existed else "created"


def ensure_home_database(data_dir: Path) -> str:
    """数据库文件损坏（例如写入时突然断电）时换回最近一份能用的备份。返回 "ok" 或 "restored"。"""
    config = _read(config_path(data_dir))
    database = Path(config["storage"]["database_path"])
    if db_engine.is_server(database) or not db_engine.is_damaged(database):
        return "ok"
    for leftover in ("-wal", "-shm"):
        database.with_name(database.name + leftover).unlink(missing_ok=True)
    os.replace(database, database.with_name(f"{database.stem}-损坏{database.suffix}"))
    backups = sorted((Path(config["storage"]["output_dir"]) / "_database_backups").glob("database-*.db"), reverse=True)
    usable = next((item for item in backups if not db_engine.is_damaged(item)), None)
    if usable:
        shutil.copy2(usable, database)
    logger.warning("数据库损坏，已恢复 %s", usable.name if usable else "为空库")
    return "restored"


def config_path(data_dir: Path) -> Path:
    return Path(data_dir) / "config.yaml"


def record_path(data_dir: Path) -> Path:
    """“准备”完成后的记录：用哪个模型、哪些显卡。"""
    return Path(data_dir) / "prepared.json"


def update_settings(path: Path, changes: Dict[str, Any]) -> None:
    """修改设置，changes 的键用点分隔，例如 {"asr.model": "small"}。"""
    path = Path(path)
    with _update_lock:
        data = _read(path)
        for dotted, value in changes.items():
            *parents, name = dotted.split(".")
            section = data
            for parent in parents:
                section = section.setdefault(parent, {})
            section[name] = value
        _write(path, data)
        _write(path, data)  # 副本也更新到最新，恢复时不会丢掉刚填的密钥
