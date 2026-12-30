"""Web 测试中心服务。"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import shlex
import struct
import subprocess
import tempfile
import threading
import time
import traceback
import wave
import ipaddress
import hashlib
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional

import yaml
import requests
from io import StringIO
from ruamel.yaml import YAML
from urllib.parse import urlparse, urlunparse

from vat.asr.split import build_split_llm_request
from vat.asr.model_source import (
    can_access_huggingface,
    has_local_whisper_cache,
    resolve_faster_whisper_repo_id,
)
from vat.asr.whisper_wrapper import WhisperASR
from vat.config import DIRECT_PROXY_SENTINEL, Config, build_starter_config, load_config
from vat.llm.client import call_llm, reset_llm_runtime_state
from vat.llm.prompts import reload_cache as reload_prompt_cache
from vat.llm.scene_identifier import SceneIdentifier
from vat.llm.video_info_translator import VideoInfoTranslator
from vat.media import extract_audio_ffmpeg, probe_media_info
from vat.translator.llm_translator import LLMTranslator
from vat.translator.types import TargetLanguage
from vat.uploaders.upload_config import DEFAULT_CONFIG_PATH as DEFAULT_UPLOAD_CONFIG_PATH, UploadConfig
from vat.utils.gpu import get_available_gpus, get_gpu_info, is_cuda_available
from vat.web.deps import get_db, get_web_config, get_web_config_path, set_web_config_path
from vat.utils.logger import setup_logger

logger = setup_logger("web.test_center")

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_PROJECT_DEFAULT_CONFIG = _PROJECT_ROOT / "config" / "default.yaml"

_DEFAULT_PREVIEW_INPUTS: Dict[str, Dict[str, Any]] = {
    "split": {
        "text": "今日はみんなで雑談するよ。最近あった面白いことをゆっくり話していこう。",
        "scene_prompt": "当前场景为杂谈，尽量保留自然口语节奏。",
    },
    "translate": {
        "segments": [
            "今日はみんな来てくれてありがとう",
            "次は新曲を歌います",
        ],
        "previous_context": {
            "1": "谢谢大家今天来看直播",
            "2": "接下来想和大家慢慢聊天",
        },
    },
    "optimize": {
        "subtitle_chunk": {
            "1": "こんフブキー！",
            "2": "今日はまったり雑談です",
        },
    },
    "scene_identify": {
        "title": "【Minecraft】建造天空城堡！",
        "description": "今天继续在我的世界里盖房子。",
    },
    "video_info_translate": {
        "title": "【初配信】みんなとおしゃべり",
        "description": "今日は初めての配信です。よろしくお願いします！",
        "tags": ["雑談", "初配信"],
        "uploader": "白上フブキ",
        "default_tid": 21,
    },
}

_NETWORK_TARGETS = (
    {"id": "youtube", "label": "YouTube", "stage": "downloader", "url": "https://www.youtube.com/robots.txt"},
    {"id": "huggingface", "label": "Hugging Face", "stage": "downloader", "url": "https://huggingface.co/robots.txt"},
    {"id": "translate", "label": "翻译 LLM", "stage": "translate", "url": ""},
    {"id": "bilibili", "label": "Bilibili", "stage": "uploader", "url": "https://api.bilibili.com/x/web-interface/nav"},
)

_NETWORK_STAGES = {
    "downloader",
    "uploader",
    "split",
    "translate",
    "optimize",
    "scene_identify",
    "video_info_translate",
}

_NETWORK_STAGE_LABELS = {
    "downloader": "下载 / YouTube",
    "uploader": "Bilibili 上传",
    "split": "字幕断句",
    "translate": "字幕翻译",
    "optimize": "字幕优化",
    "scene_identify": "场景识别",
    "video_info_translate": "视频信息翻译",
}

_UPLOAD_REFERENCE_DESCRIPTIONS = {
    "bilibili.copyright": "投稿版权类型，1=自制，2=转载。",
    "bilibili.default_tid": "默认分区 ID，上传时作为推荐分区的回退值。",
    "bilibili.default_tags": "默认标签列表，会与翻译/生成标签一起参与上传。",
    "bilibili.auto_cover": "是否自动使用视频封面。",
    "bilibili.cover_source": "自动封面的来源，通常为 thumbnail。",
    "bilibili.season_id": "默认加入的 B 站合集 ID，null 表示不自动加入。",
    "bilibili.templates.title": "投稿标题模板，支持 ${变量名} 形式的模板变量。",
    "bilibili.templates.description": "投稿简介模板，支持多行文本和模板变量。",
    "bilibili.templates.custom_vars": "自定义模板变量字典，可在 title/description 中引用。",
}


def _resolve_active_config_path() -> Path:
    explicit_path = get_web_config_path()
    if explicit_path:
        return Path(explicit_path).expanduser().resolve()

    cwd_config = Path("config/config.yaml")
    if cwd_config.exists():
        return cwd_config.resolve()

    cwd_default = Path("config/default.yaml")
    if cwd_default.exists():
        return cwd_default.resolve()

    if _PROJECT_DEFAULT_CONFIG.exists():
        return _PROJECT_DEFAULT_CONFIG.resolve()

    raise RuntimeError("未找到可编辑的配置文件")


def _resolve_main_config_io_paths() -> Dict[str, Path]:
    source_path = _resolve_active_config_path()
    save_path = source_path
    if source_path.name == "default.yaml":
        save_path = source_path.with_name("config.yaml")
    return {"source_path": source_path, "save_path": save_path}


def _resolve_upload_config_path() -> Path:
    return DEFAULT_UPLOAD_CONFIG_PATH.expanduser().resolve()


def _load_config_dict_from_text(text: str) -> Dict[str, Any]:
    parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict):
        raise ValueError("配置文件根节点必须是 YAML 字典对象")
    return parsed


def _load_upload_config_dict_from_text(text: str) -> Dict[str, Any]:
    parsed = yaml.safe_load(text)
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ValueError("Upload 配置文件根节点必须是 YAML 字典对象")
    return parsed


def _backup_dir_for(config_path: Path) -> Path:
    return config_path.parent / ".web_backups" / config_path.name


def _list_backups(config_path: Path) -> List[Dict[str, Any]]:
    backup_dir = _backup_dir_for(config_path)
    if not backup_dir.exists():
        return []
    backups = []
    for path in sorted(backup_dir.glob("*.bak"), reverse=True):
        stat = path.stat()
        backups.append(
            {
                "name": path.name,
                "path": str(path),
                "size": stat.st_size,
                "modified_at": stat.st_mtime,
            }
        )
    return backups


def _create_backup(config_path: Path) -> Optional[Dict[str, Any]]:
    if not config_path.exists():
        return None
    backup_dir = _backup_dir_for(config_path)
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"{config_path.name}.{timestamp}.bak"
    shutil.copy2(config_path, backup_path)
    return {
        "name": backup_path.name,
        "path": str(backup_path),
        "size": backup_path.stat().st_size,
    }


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


def _reload_web_runtime(config_path: Path) -> None:
    set_web_config_path(str(config_path))
    reset_llm_runtime_state()
    reload_prompt_cache()
    load_config(str(config_path))


def _mask_secret(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:3]}***{secret[-2:]}"


_SECRET_KEY = re.compile(r"(api_?key|token|secret|password|passwd)$", re.IGNORECASE)
_URL_PASSWORD = re.compile(r"(?<=://)([^/@\s:]*):([^/@\s]+)@")
_HIDDEN = "***"


def _find_secrets(data: Any, prefix: str = "") -> Dict[str, str]:
    """设置里的密钥和密码：所在位置 → 原值。写成 ${变量名} 的不算，它本身不是密钥。"""
    found: Dict[str, str] = {}
    items = data.items() if isinstance(data, dict) else enumerate(data) if isinstance(data, list) else ()
    for key, value in items:
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, (dict, list)):
            found.update(_find_secrets(value, path))
        elif isinstance(value, str) and value and not value.startswith("${") and (
                _SECRET_KEY.search(str(key)) or _URL_PASSWORD.search(value)):
            found[path] = value
    return found


def _placeholders(secrets: Dict[str, str]) -> Dict[str, str]:
    """原值 → 网页上显示的样子。两个密钥的首尾恰好相同时加上序号，保存时才能分清。"""
    shown: Dict[str, str] = {}
    for value in dict.fromkeys(secrets.values()):
        if _URL_PASSWORD.search(value):
            text = _URL_PASSWORD.sub(rf"\1:{_HIDDEN}@", value)
        elif len(value) > 12 and re.fullmatch(r"[A-Za-z0-9][\w.-]*", value):
            text = _mask_secret(value)
        else:
            text = f"已保存{_HIDDEN}"
        repeated = sum(1 for other in shown.values() if other.split("（")[0] == text)
        shown[value] = f"{text}（{repeated + 1}）" if repeated else text
    return shown


def _swap_values(text: str, changes: Dict[str, str]) -> str:
    """把 YAML 文本里某些值整个换掉，其余内容、引号和注释不动。"""
    for old, new in sorted(changes.items(), key=lambda item: -len(item[0])):
        pattern = rf"""(?m)(?<![^\s"']){re.escape(old)}(?=["']?[ \t]*(?:[,}}\]]|#|$))"""
        text = re.sub(pattern, lambda _match: new, text)
    return text


def _secrets_or_none(text: str) -> Optional[Dict[str, str]]:
    """文本里的密钥；换过以后不再是合法 YAML 时返回 None。"""
    try:
        return _find_secrets(_load_config_dict_from_text(text))
    except (yaml.YAMLError, ValueError):
        return None


def _hide_secrets(text: str) -> str:
    """返回可以发给浏览器的配置文本。"""
    secrets = _find_secrets(_load_config_dict_from_text(text))
    shown = _placeholders(secrets)
    hidden = _swap_values(text, shown)
    if _secrets_or_none(hidden) != {path: shown[value] for path, value in secrets.items()}:  # 写法特殊、按行换不掉的，按位置改
        hidden = _render_form_updates_preserving_comments(
            text, {path: shown[value] for path, value in secrets.items()})
    return hidden


def _restore_secrets(text: str, stored_text: str) -> str:
    """网页上没有改动过的密钥换回原值。"""
    shown = _placeholders(_find_secrets(_load_config_dict_from_text(stored_text)))
    originals = {placeholder: value for value, placeholder in shown.items()}
    submitted = _find_secrets(_load_config_dict_from_text(text))
    restored = _swap_values(text, originals)
    if _secrets_or_none(restored) != {path: originals.get(value, value) for path, value in submitted.items()}:
        restored = _render_form_updates_preserving_comments(
            text, {path: originals[value] for path, value in submitted.items() if value in originals})
    if any(_HIDDEN in value for value in _find_secrets(_load_config_dict_from_text(restored)).values()):
        raise ValueError("有密钥只填了隐藏后的样子（带 ***）。请刷新页面重新编辑，或者把完整的密钥填进去。")
    return restored


def _infer_type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    if value is None:
        return "null"
    return "str"


def _flatten_dict(data: Dict[str, Any], prefix: str = "") -> Iterable[Dict[str, Any]]:
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else key
        item = {"path": path, "type": _infer_type_name(value), "example": value}
        yield item
        if isinstance(value, dict):
            yield from _flatten_dict(value, path)


def _parse_yaml_comments(reference_path: Path) -> Dict[str, str]:
    comments: Dict[str, str] = {}
    pending: List[str] = []
    stack: List[tuple[int, str]] = []
    for raw_line in reference_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            pending = []
            continue
        if stripped.startswith("#"):
            pending.append(stripped.lstrip("#").strip())
            continue
        if stripped.startswith("- "):
            pending = []
            continue
        if ":" not in stripped:
            pending = []
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))
        key = stripped.split(":", 1)[0].strip()
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, key))
        full_path = ".".join(name for _, name in stack)
        inline_comment = ""
        if " #" in raw_line:
            inline_comment = raw_line.split(" #", 1)[1].strip()
        desc_parts = [part for part in pending if part]
        if inline_comment:
            desc_parts.append(inline_comment)
        if desc_parts:
            comments[full_path] = " ".join(desc_parts)
        pending = []
    return comments


def _build_reference_items(current_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    starter = build_starter_config()
    comments = _parse_yaml_comments(_PROJECT_DEFAULT_CONFIG) if _PROJECT_DEFAULT_CONFIG.exists() else {}
    current_map = {item["path"]: item["example"] for item in _flatten_dict(current_config)}

    reference_items: List[Dict[str, Any]] = []
    for item in _flatten_dict(starter):
        path = item["path"]
        reference_items.append(
            {
                "path": path,
                "type": item["type"],
                "example": item["example"],
                "current_value": current_map.get(path, item["example"]),
                "source": "显式配置" if path in current_map else "默认/继承",
                "description": comments.get(path, ""),
            }
        )
    return reference_items


def _apply_reference_descriptions(
    reference_items: List[Dict[str, Any]],
    description_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    for item in reference_items:
        description = description_map.get(item["path"])
        if description:
            item["description"] = description
    return reference_items


def get_main_config_editor_state() -> Dict[str, Any]:
    io_paths = _resolve_main_config_io_paths()
    source_path = io_paths["source_path"]
    save_path = io_paths["save_path"]
    yaml_text = _hide_secrets(source_path.read_text(encoding="utf-8"))
    current_config = _load_config_dict_from_text(yaml_text)
    return {
        "path": str(source_path),
        "source_path": str(source_path),
        "save_path": str(save_path),
        "yaml_text": yaml_text,
        "structured_data": current_config,
        "reference_items": _build_reference_items(current_config),
        "backups": _list_backups(save_path),
        "notes": [
            f"当前读取: {source_path}",
            f"保存目标: {save_path}",
            "结构化编辑会校验 YAML 和 Config 契约；如果当前来源是 default.yaml，会保存到 config.yaml 作为优先级更高的覆盖文件。",
        ],
    }


def get_upload_config_editor_state() -> Dict[str, Any]:
    config_path = _resolve_upload_config_path()
    if config_path.exists():
        yaml_text = config_path.read_text(encoding="utf-8")
        current_config = _load_upload_config_dict_from_text(yaml_text)
    else:
        current_config = UploadConfig().to_dict()
        yaml_text = yaml.dump(current_config, allow_unicode=True, default_flow_style=False, sort_keys=False)

    reference_items = _apply_reference_descriptions(
        list(_flatten_dict(UploadConfig().to_dict())),
        _UPLOAD_REFERENCE_DESCRIPTIONS,
    )
    current_map = {item["path"]: item["example"] for item in _flatten_dict(current_config)}
    for item in reference_items:
        item["current_value"] = current_map.get(item["path"], item["example"])
        item["source"] = "显式配置" if item["path"] in current_map else "默认/继承"

    return {
        "path": str(config_path),
        "yaml_text": yaml_text,
        "structured_data": current_config,
        "reference_items": reference_items,
        "backups": _list_backups(config_path),
        "notes": [
            "这里编辑的是 config/upload.yaml，对应 B站投稿模板和默认上传参数。",
            "保存前会自动备份；保存后不会重排字段，只直接写入你编辑后的 YAML 文本。",
            "B站设置页读取的也是这份文件，因此这里保存后那边会同步生效。",
        ],
    }


def save_main_config_text(text: str) -> Dict[str, Any]:
    io_paths = _resolve_main_config_io_paths()
    source_path = io_paths["source_path"]
    config_path = io_paths["save_path"]
    text = _restore_secrets(text, source_path.read_text(encoding="utf-8"))
    parsed = _load_config_dict_from_text(text)
    Config.from_dict(copy.deepcopy(parsed))
    backup = _create_backup(config_path) if config_path.exists() else None
    _atomic_write_text(config_path, text)
    _reload_web_runtime(config_path)
    return {
        "path": str(config_path),
        "source_path": str(source_path),
        "save_path": str(config_path),
        "backup": backup,
        "reloaded": True,
        "backups": _list_backups(config_path),
    }


def save_upload_config_text(text: str) -> Dict[str, Any]:
    config_path = _resolve_upload_config_path()
    parsed = _load_upload_config_dict_from_text(text)
    UploadConfig.from_dict(copy.deepcopy(parsed))
    backup = _create_backup(config_path) if config_path.exists() else None
    _atomic_write_text(config_path, text)
    return {
        "path": str(config_path),
        "backup": backup,
        "reloaded": True,
        "backups": _list_backups(config_path),
    }


def _set_nested_value(data: Dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cursor: Any = data
    for key in parts[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            cursor[key] = {}
        cursor = cursor[key]
    cursor[parts[-1]] = value


def save_main_config_form_data(updates: Dict[str, Any]) -> Dict[str, Any]:
    io_paths = _resolve_main_config_io_paths()
    source_path = io_paths["source_path"]
    config_path = io_paths["save_path"]
    if config_path.exists():
        current = _load_config_dict_from_text(config_path.read_text(encoding="utf-8"))
    else:
        current = _load_config_dict_from_text(source_path.read_text(encoding="utf-8"))
    source_text = config_path.read_text(encoding="utf-8") if config_path.exists() else source_path.read_text(encoding="utf-8")
    secrets = _find_secrets(_load_config_dict_from_text(source_text))
    shown = _placeholders(secrets)
    # 没有改动过的密钥提交上来仍是隐藏后的样子，跳过它
    changed = {path: value for path, value in updates.items() if path not in secrets or value != shown[secrets[path]]}
    yaml_text = _render_form_updates_preserving_comments(source_text, changed)
    result = save_main_config_text(yaml_text)
    result["applied_updates"] = {path: _HIDDEN if _find_secrets({path: value}) else value
                                 for path, value in updates.items()}
    return result


def save_upload_config_form_data(updates: Dict[str, Any]) -> Dict[str, Any]:
    config_path = _resolve_upload_config_path()
    if config_path.exists():
        current = _load_upload_config_dict_from_text(config_path.read_text(encoding="utf-8"))
    else:
        current = UploadConfig().to_dict()
    source_text = (
        config_path.read_text(encoding="utf-8")
        if config_path.exists()
        else yaml.safe_dump(current, allow_unicode=True, sort_keys=False)
    )
    yaml_text = _render_form_updates_preserving_comments(source_text, updates)
    UploadConfig.from_dict(copy.deepcopy(_load_upload_config_dict_from_text(yaml_text)))
    result = save_upload_config_text(yaml_text)
    result["applied_updates"] = updates
    return result


def _render_form_updates_preserving_comments(source_text: str, updates: Dict[str, Any]) -> str:
    """Apply nested form edits with a round-trip YAML emitter.

    PyYAML's dump rebuilds the document and discards comments. ruamel's
    round-trip mode retains comments, quoted scalars, and ordering while still
    validating the resulting YAML before it is written.
    """
    parser = YAML(typ="rt")
    parser.preserve_quotes = True
    data = parser.load(source_text) or {}
    for path, value in updates.items():
        _set_nested_value(data, path, value)
    output = StringIO()
    parser.dump(data, output)
    return output.getvalue()


def restore_main_config_backup(backup_name: str) -> Dict[str, Any]:
    config_path = _resolve_main_config_io_paths()["save_path"]
    backup_path = _backup_dir_for(config_path) / backup_name
    if not backup_path.exists():
        raise FileNotFoundError(f"备份不存在: {backup_name}")
    backup_text = backup_path.read_text(encoding="utf-8")
    result = save_main_config_text(backup_text)
    result["restored_from"] = backup_name
    result["restored"] = True
    return result


def restore_upload_config_backup(backup_name: str) -> Dict[str, Any]:
    config_path = _resolve_upload_config_path()
    backup_path = _backup_dir_for(config_path) / backup_name
    if not backup_path.exists():
        raise FileNotFoundError(f"备份不存在: {backup_name}")
    backup_text = backup_path.read_text(encoding="utf-8")
    result = save_upload_config_text(backup_text)
    result["restored_from"] = backup_name
    result["restored"] = True
    return result


def _resolve_target_provider(base_url: str, config: Config) -> str:
    if base_url:
        return "openai_compatible"
    return config.llm.provider


def _build_stage_target(
    *,
    target_id: str,
    label: str,
    model: str,
    api_key: str,
    base_url: str,
    proxy: Optional[str],
    provider: str,
) -> Dict[str, Any]:
    return {
        "id": target_id,
        "label": label,
        "provider": provider,
        "model": model,
        "base_url": _redact_url(base_url),
        "proxy": _redact_proxy(proxy),
        "api_key_configured": bool(api_key),
        "api_key_masked": _mask_secret(api_key),
    }


def list_llm_targets() -> Dict[str, Any]:
    config = get_web_config()
    targets: List[Dict[str, Any]] = []

    global_provider = _resolve_target_provider(config.llm.base_url, config)
    targets.append(
        _build_stage_target(
            target_id="global",
            label="全局 LLM",
            model=config.llm.model,
            api_key=config.llm.api_key,
            base_url=config.llm.base_url,
            proxy=config.proxy.get_proxy() or "",
            provider=global_provider,
        )
    )

    split_creds = config.get_stage_llm_credentials("split")
    targets.append(
        _build_stage_target(
            target_id="split",
            label="Split 断句",
            model=split_creds["model"],
            api_key=split_creds["api_key"],
            base_url=split_creds["base_url"],
            proxy=config.get_stage_proxy("split"),
            provider=_resolve_target_provider(split_creds["base_url"], config),
        )
    )

    translate_creds = config.get_stage_llm_credentials("translate")
    targets.append(
        _build_stage_target(
            target_id="translate",
            label="Translate 翻译",
            model=translate_creds["model"],
            api_key=translate_creds["api_key"],
            base_url=translate_creds["base_url"],
            proxy=config.get_stage_proxy("translate"),
            provider=_resolve_target_provider(translate_creds["base_url"], config),
        )
    )

    optimize_creds = config.get_optimize_effective_config()
    targets.append(
        _build_stage_target(
            target_id="optimize",
            label="Optimize 优化",
            model=optimize_creds["model"],
            api_key=optimize_creds["api_key"],
            base_url=optimize_creds["base_url"],
            proxy=config.get_stage_proxy("optimize"),
            provider=_resolve_target_provider(optimize_creds["base_url"], config),
        )
    )

    scene_model = config.downloader.scene_identify.model or config.llm.model
    scene_api_key = config.downloader.scene_identify.api_key or config.llm.api_key
    scene_base_url = config.downloader.scene_identify.base_url or config.llm.base_url
    targets.append(
        _build_stage_target(
            target_id="scene_identify",
            label="Scene Identify 场景识别",
            model=scene_model,
            api_key=scene_api_key,
            base_url=scene_base_url,
            proxy=config.get_stage_proxy("scene_identify"),
            provider=_resolve_target_provider(scene_base_url, config),
        )
    )

    vit_model = config.downloader.video_info_translate.model or config.llm.model
    vit_api_key = config.downloader.video_info_translate.api_key or config.llm.api_key
    vit_base_url = config.downloader.video_info_translate.base_url or config.llm.base_url
    targets.append(
        _build_stage_target(
            target_id="video_info_translate",
            label="Video Info Translate 视频信息翻译",
            model=vit_model,
            api_key=vit_api_key,
            base_url=vit_base_url,
            proxy=config.get_stage_proxy("video_info_translate"),
            provider=_resolve_target_provider(vit_base_url, config),
        )
    )

    return {"targets": targets}


def _find_target(target_id: str) -> Dict[str, Any]:
    for target in list_llm_targets()["targets"]:
        if target["id"] == target_id:
            return target
    raise ValueError(f"未知的 LLM 测试目标: {target_id}")


def _build_llm_reproduction(target: Dict[str, Any], request_payload: Dict[str, Any]) -> Dict[str, Any]:
    endpoint = ""
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    body = {
        "model": request_payload["model"],
        "messages": request_payload["messages"],
        "temperature": request_payload.get("temperature", 0.0),
        "max_tokens": request_payload.get("max_tokens"),
    }
    body = {key: value for key, value in body.items() if value is not None}

    if target["provider"] == "openai_compatible":
        base_url = _redact_url(request_payload["base_url"]).rstrip("/")
        endpoint = f"{base_url}/chat/completions"
        if request_payload.get("api_key"):
            headers["Authorization"] = "Bearer <API_KEY>"
    else:
        endpoint = _redact_url(request_payload["base_url"]) or "<需要按当前 provider 手动补 endpoint>"

    curl_parts = [
        "curl -X POST",
        shlex.quote(endpoint),
    ]
    for key, value in headers.items():
        curl_parts.append(f"-H {shlex.quote(f'{key}: {value}')}")
    curl_parts.append(f"--data-raw {shlex.quote(json.dumps(body, ensure_ascii=False))}")
    return {
        "endpoint": endpoint,
        "headers": headers,
        "body": body,
        "curl_command": " ".join(curl_parts),
        "proxy": _redact_proxy(request_payload.get("proxy")),
    }


def run_llm_connectivity_test(target_id: str) -> Dict[str, Any]:
    target = _find_target(target_id)
    request_payload = {
        "messages": [
            {"role": "system", "content": "You are a connectivity test assistant."},
            {"role": "user", "content": "Reply with EXACTLY OK"},
        ],
        "model": target["model"],
        "temperature": 0.0,
        "api_key": "" if not target["api_key_configured"] else _get_target_secret(target_id, "api_key"),
        "base_url": target["base_url"],
        "proxy": target["proxy"],
        "max_tokens": 8,
    }
    start = time.perf_counter()
    try:
        response = call_llm(**request_payload)
        duration_ms = int((time.perf_counter() - start) * 1000)
        raw_output = response.choices[0].message.content if response and response.choices else ""
        return {
            "target_id": target_id,
            "target": target,
            "ok": bool(raw_output.strip()),
            "exact_ok": raw_output.strip() == "OK",
            "status": "success" if raw_output.strip() else "empty",
            "summary": "返回成功" if raw_output.strip() else "返回为空",
            "duration_ms": duration_ms,
            "request": _sanitize_request(request_payload),
            "reproduction": _build_llm_reproduction(target, request_payload),
            "response": {
                "text": raw_output.strip(),
                "raw_output": raw_output,
                "choice_count": len(getattr(response, "choices", []) or []),
            },
            "error": None,
            "traceback": "",
        }
    except Exception as exc:
        duration_ms = int((time.perf_counter() - start) * 1000)
        return {
            "target_id": target_id,
            "target": target,
            "ok": False,
            "exact_ok": False,
            "status": "error",
            "summary": str(exc),
            "duration_ms": duration_ms,
            "request": _sanitize_request(request_payload),
            "reproduction": _build_llm_reproduction(target, request_payload),
            "response": {
                "text": "",
                "raw_output": "",
                "choice_count": 0,
            },
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
            "traceback": traceback.format_exc(),
        }


def run_all_llm_connectivity_tests() -> Dict[str, Any]:
    results = [run_llm_connectivity_test(target["id"]) for target in list_llm_targets()["targets"]]
    return {
        "results": results,
        "summary": {
            "total": len(results),
            "success": sum(1 for item in results if item.get("ok")),
            "failed": sum(1 for item in results if not item.get("ok")),
        },
    }


def _redact_url(url: str) -> str:
    """返回可展示的 URL，去除凭据、查询参数和 fragment。"""
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        return url
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    return urlunparse((parsed.scheme, host, parsed.path, "", "", ""))


def _redact_proxy(proxy: Optional[str]) -> str:
    """在 Web 返回值中隐藏代理凭据。"""
    if not proxy:
        return ""
    parsed = urlparse(proxy)
    if not parsed.scheme or not parsed.netloc:
        return "***"
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    if parsed.username or parsed.password:
        return f"{parsed.scheme}://***@{host}"
    return f"{parsed.scheme}://{host}"


def _network_request(
    url: str,
    proxy: Optional[str],
    headers: Optional[Dict[str, str]] = None,
    *,
    inherit_env: bool = False,
) -> Dict[str, Any]:
    """Probe one URL with an explicit route or the configured host environment."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"网络测试地址必须是 HTTP(S) URL: {url}")
    hostname = (parsed.hostname or "").strip().lower()
    if parsed.username or parsed.password:
        raise ValueError("网络测试地址不能包含 URL 用户凭据")
    if hostname in {"localhost", "localhost.localdomain"}:
        raise ValueError("网络测试不允许访问 localhost")
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        address = None
    if address is not None and (address.is_private or address.is_loopback or address.is_link_local or address.is_unspecified):
        raise ValueError("网络测试不允许访问本机或内网地址")
    started = time.perf_counter()
    session = requests.Session()
    session.trust_env = inherit_env
    if proxy:
        session.proxies.update({"http": proxy, "https": proxy})
    try:
        response = session.get(
            url,
            headers=headers or {"User-Agent": "VAT-network-test/1.0"},
            timeout=(5, 15),
            allow_redirects=True,
        )
        # HTTP 错误说明链路已到达，但不是一个可用的目标接口；二者必须
        # 分开返回，否则 401/403/404/429 会在页面上被误报为“成功”。
        reachable = 100 <= response.status_code < 600
        usable = 200 <= response.status_code < 400
        return {
            "ok": usable,
            "reachable": reachable,
            "usable": usable,
            "status_code": response.status_code,
            "final_url": _redact_url(response.url),
            "duration_ms": int((time.perf_counter() - started) * 1000),
            "error": None,
        }
    except requests.RequestException as exc:
        error = str(exc).replace(url, _redact_url(url))
        if proxy:
            error = error.replace(proxy, _redact_proxy(proxy))
        return {
            "ok": False,
            "reachable": False,
            "usable": False,
            "status_code": None,
            "final_url": "",
            "duration_ms": int((time.perf_counter() - started) * 1000),
            "error": f"{type(exc).__name__}: {error}",
        }
    finally:
        session.close()


def _network_target(target_id: str, url: str = "", stage: str = "") -> Dict[str, Any]:
    config = get_web_config()
    target = next((item for item in _NETWORK_TARGETS if item["id"] == target_id), None)
    if target is None and not url:
        raise ValueError(f"未知网络测试目标: {target_id}")
    target = dict(target or {"id": target_id, "label": target_id, "stage": stage or "downloader", "url": url})
    target_stage = stage or target["stage"]
    if target_stage not in _NETWORK_STAGES:
        raise ValueError(f"未知网络阶段: {target_stage}")
    llm_stages = {"translate", "split", "optimize", "scene_identify", "video_info_translate"}
    if target_id in {item["id"] for item in _NETWORK_TARGETS}:
        allowed_stages = llm_stages if target_id == "translate" else {target["stage"]}
        if target_stage not in allowed_stages:
            raise ValueError("测试目标与业务阶段不匹配")
    target_url = url or target["url"]
    if url and target_id in {item["id"] for item in _NETWORK_TARGETS}:
        raise ValueError("内置目标不能覆写 URL，请使用自定义 target_id")
    headers: Dict[str, str] = {}
    if target_id == "translate":
        base_url = _get_target_secret(target_stage, "base_url").rstrip("/")
        if not url:
            if not base_url:
                raise ValueError("还没有填写翻译服务的接口地址（base_url）")
            target_url = f"{base_url}/models"
        api_key = _get_target_secret(target_stage, "api_key")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
    # Match the downloader/playlist runtime: an ordered candidate list is the
    # actual route when configured, while a stage override/global proxy remains
    # the single fallback for older configs.  Keep every attempt so the Web UI
    # can distinguish a bad first exit from a bad destination.
    proxy = config.get_stage_proxy(target_stage)
    direct_override = bool(
        getattr(getattr(config, "proxy", None), "is_direct_override", lambda _stage: False)(target_stage)
    )
    if direct_override:
        proxy_candidates = []
    elif target_stage == "downloader":
        proxy_candidates = list(config.get_stage_proxy_candidates(target_stage))
    else:
        proxy_candidates = []
    if proxy and proxy not in proxy_candidates:
        proxy_candidates.insert(0, proxy)

    client_route = (
        config.get_stage_proxy_for_client(target_stage)
        if hasattr(config, "get_stage_proxy_for_client")
        else (DIRECT_PROXY_SENTINEL if direct_override else proxy)
    )
    inherit_env = not proxy_candidates and client_route is None

    proxy_attempts: List[Dict[str, Any]] = []
    if proxy_candidates:
        effective = None
        effective_proxy = proxy_candidates[0]
        for candidate in proxy_candidates:
            attempt = _network_request(target_url, candidate, headers)
            proxy_attempts.append({
                "proxy": _redact_proxy(candidate),
                **attempt,
            })
            effective = attempt
            effective_proxy = candidate
            if attempt["ok"]:
                break
    else:
        effective = _network_request(target_url, None, headers, inherit_env=inherit_env)
        effective_proxy = None

    direct_fallback = None
    if proxy_candidates and not effective["ok"]:
        direct_fallback = _network_request(target_url, None, headers)
    return {
        "target_id": target["id"],
        "label": target["label"],
        "stage": target_stage,
        "url": _redact_url(target_url),
        "proxy": _redact_proxy(effective_proxy),
        "proxy_candidates": [_redact_proxy(candidate) for candidate in proxy_candidates],
        "proxy_attempts": proxy_attempts,
        "route": (
            "proxy"
            if proxy_candidates
            else "environment"
            if inherit_env
            else "direct"
        ),
        "ok": effective["ok"],
        "effective": effective,
        "direct_fallback": direct_fallback,
        "diagnosis": (
            "代理路由失败，但直连可用：应修正该阶段代理"
            if direct_fallback and direct_fallback["ok"]
            else "代理与直连均可达，但目标均返回拒绝或错误状态"
            if direct_fallback and direct_fallback.get("reachable")
            else "代理和直连均失败"
            if direct_fallback and not direct_fallback["ok"]
            else "请求路由可用"
            if effective["ok"]
            else "网络可达，但目标返回拒绝或错误状态"
            if effective.get("reachable")
            else "直连路由失败"
        ),
    }


def run_network_connectivity_test(target_id: str, url: str = "", stage: str = "") -> Dict[str, Any]:
    """测试单个网络目标，结果区分有效路由与直连回退。"""
    try:
        return _network_target(target_id, url=url, stage=stage)
    except Exception as exc:
        return {"target_id": target_id, "ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}}


def run_all_network_connectivity_tests() -> Dict[str, Any]:
    results = [run_network_connectivity_test(item["id"]) for item in _NETWORK_TARGETS]
    return {
        "results": results,
        "summary": {
            "total": len(results),
            "success": sum(1 for item in results if item.get("ok")),
            "failed": sum(1 for item in results if not item.get("ok")),
            "proxy_fallbacks": sum(1 for item in results if (item.get("direct_fallback") or {}).get("ok")),
        },
    }


def list_network_targets() -> Dict[str, Any]:
    return {"targets": [dict(item) for item in _NETWORK_TARGETS]}


def _local_network_proxy_urls() -> List[str]:
    """仅发现已知 Clash 端口是否监听；不改变节点，也不发送代理流量。"""
    urls = []
    for port in [*range(26900, 26910), 26940, 26962]:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.05):
                urls.append(f"http://127.0.0.1:{port}")
        except OSError:
            continue
    return urls


def _network_proxy_choices(config: Config) -> Dict[str, str]:
    """Opaque IDs keep authenticated proxy URLs on the server."""
    urls = [config.proxy.http_proxy, *config.proxy.overrides.values()]
    urls.extend(url for candidates in config.proxy.candidates.values() for url in candidates)
    configured_local_ports = {
        urlparse(url).port for url in urls
        if urlparse(url).hostname in {"localhost", "127.0.0.1", "::1"}
    }
    urls.extend(url for url in _local_network_proxy_urls() if urlparse(url).port not in configured_local_ports)
    return {
        "proxy-" + hashlib.sha256(url.encode()).hexdigest()[:20]: url
        for url in urls
        if url and urlparse(url).netloc
    }


def list_network_routes() -> Dict[str, Any]:
    """返回阶段的已保存路由和可选出口，不向浏览器返回代理凭据。"""
    config = get_web_config()
    choices = _network_proxy_choices(config)
    choice_ids = {url: choice_id for choice_id, url in choices.items()}
    stages = []
    for stage, label in _NETWORK_STAGE_LABELS.items():
        override = config.proxy.overrides.get(stage, "")
        candidates = config.get_stage_proxy_candidates(stage) if stage == "downloader" else []
        proxy = config.get_stage_proxy(stage)
        if proxy and proxy not in candidates:
            candidates.insert(0, proxy)
        client_route = config.get_stage_proxy_for_client(stage)
        route_id = "inherit"
        if config.proxy.is_direct_override(stage):
            route_id = "direct"
        elif override:
            route_id = choice_ids[override]
        elif stage == "downloader" and candidates and config.proxy.candidates.get(stage):
            route_id = choice_ids[candidates[0]]
        stages.append({
            "stage": stage,
            "label": label,
            "route_id": route_id,
            "effective_route": "proxy" if candidates else "direct" if client_route == DIRECT_PROXY_SENTINEL else "environment",
            "proxy_candidates": [_redact_proxy(url) for url in candidates],
        })
    return {
        "stages": stages,
        "options": [
            {"id": "inherit", "label": "继承上级 / 全局"},
            {"id": "direct", "label": "直连（不使用代理）"},
            *[{"id": choice_id, "label": _redact_proxy(url)} for choice_id, url in choices.items()],
        ],
    }


def save_network_route(stage: str, route_id: str) -> Dict[str, Any]:
    """保存主出口，保留已有备用；继承清除本阶段覆盖和备用。"""
    if stage not in _NETWORK_STAGES:
        raise ValueError("未知网络阶段")
    config = get_web_config()
    if route_id == "inherit":
        updates = {f"proxy.{stage}": "", f"proxy.candidates.{stage}": []}
    elif route_id == "direct":
        updates = {f"proxy.{stage}": "direct"}
    else:
        choices = _network_proxy_choices(config)
        if route_id not in choices:
            raise ValueError("出口已不可用，请刷新网络配置后重新选择")
        proxy = choices[route_id]
        updates = {f"proxy.{stage}": proxy}
        candidates = config.proxy.candidates.get(stage, [])
        if candidates:
            updates[f"proxy.candidates.{stage}"] = [proxy, *[url for url in candidates if url != proxy]]
    result = save_main_config_form_data(updates)
    result.pop("applied_updates", None)
    result["routes"] = list_network_routes()
    return result


def _get_target_secret(target_id: str, secret_name: str) -> str:
    config = get_web_config()
    if target_id == "global":
        return getattr(config.llm, secret_name)
    if target_id == "split":
        return config.get_stage_llm_credentials("split")[secret_name]
    if target_id == "translate":
        return config.get_stage_llm_credentials("translate")[secret_name]
    if target_id == "optimize":
        return config.get_optimize_effective_config()[secret_name]
    if target_id == "scene_identify":
        override = getattr(config.downloader.scene_identify, secret_name)
        return override or getattr(config.llm, secret_name)
    if target_id == "video_info_translate":
        override = getattr(config.downloader.video_info_translate, secret_name)
        return override or getattr(config.llm, secret_name)
    raise ValueError(f"未知的 LLM 测试目标: {target_id}")


def _make_translator_for_preview(config: Config) -> LLMTranslator:
    optimize_cfg = config.get_optimize_effective_config()
    translate_creds = config.get_stage_llm_credentials("translate")
    return LLMTranslator(
        thread_num=config.translator.llm.thread_num,
        batch_num=config.translator.llm.batch_size,
        target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        output_dir=tempfile.gettempdir(),
        model=translate_creds["model"],
        custom_translate_prompt=config.translator.llm.custom_prompt,
        is_reflect=config.translator.llm.enable_reflect,
        enable_optimize=config.translator.llm.optimize.enable,
        custom_optimize_prompt=config.translator.llm.optimize.custom_prompt,
        enable_context=config.translator.llm.enable_context,
        api_key=translate_creds["api_key"],
        base_url=translate_creds["base_url"],
        optimize_model=optimize_cfg["model"],
        optimize_api_key=optimize_cfg["api_key"],
        optimize_base_url=optimize_cfg["base_url"],
        proxy=config.get_stage_proxy_for_client("translate") or "",
        optimize_proxy=config.get_stage_proxy_for_client("optimize") or "",
        enable_fallback=config.translator.llm.enable_fallback,
        reasoning_effort=translate_creds["reasoning_effort"],
        optimize_reasoning_effort=optimize_cfg["reasoning_effort"],
    )


def _sanitize_request(request: Dict[str, Any]) -> Dict[str, Any]:
    safe_request = copy.deepcopy(request)
    safe_request["api_key_masked"] = _mask_secret(safe_request.get("api_key", ""))
    safe_request["api_key"] = "***" if safe_request.get("api_key") else ""
    safe_request["proxy"] = _redact_proxy(safe_request.get("proxy"))
    return safe_request


def build_prompt_preview(stage: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    config = get_web_config()
    overrides = overrides or {}

    if stage == "split":
        default = _DEFAULT_PREVIEW_INPUTS["split"]
        effective_input = {
            "text": overrides.get("text", default["text"]),
            "scene_prompt": overrides.get("scene_prompt", default["scene_prompt"]),
        }
        split_creds = config.get_stage_llm_credentials("split")
        request = build_split_llm_request(
            text=effective_input["text"],
            model=split_creds["model"],
            max_word_count_cjk=config.asr.split.max_words_cjk,
            max_word_count_english=config.asr.split.max_words_english,
            min_word_count_cjk=config.asr.split.min_words_cjk,
            min_word_count_english=config.asr.split.min_words_english,
            recommend_word_count_cjk=config.asr.split.recommend_words_cjk,
            recommend_word_count_english=config.asr.split.recommend_words_english,
            scene_prompt=effective_input["scene_prompt"],
            mode=config.asr.split.mode,
            api_key=split_creds["api_key"],
            base_url=split_creds["base_url"],
            proxy=config.get_stage_proxy_for_client("split") or "",
            reasoning_effort=split_creds["reasoning_effort"],
        )
    elif stage == "translate":
        default = _DEFAULT_PREVIEW_INPUTS["translate"]
        effective_input = {
            "segments": overrides.get("segments", default["segments"]),
            "previous_context": overrides.get("previous_context", default["previous_context"]),
        }
        translator = _make_translator_for_preview(config)
        translator._previous_batch_result = effective_input["previous_context"]
        request = translator.build_translate_llm_request(
            [
                SimpleNamespace(index=1, original_text=segment)
                for segment in effective_input["segments"]
            ]
        )
    elif stage == "optimize":
        default = _DEFAULT_PREVIEW_INPUTS["optimize"]
        effective_input = {
            "subtitle_chunk": overrides.get("subtitle_chunk", default["subtitle_chunk"]),
        }
        translator = _make_translator_for_preview(config)
        request = translator.build_optimize_llm_request(
            effective_input["subtitle_chunk"]
        )
    elif stage == "scene_identify":
        default = _DEFAULT_PREVIEW_INPUTS["scene_identify"]
        effective_input = {
            "title": overrides.get("title", default["title"]),
            "description": overrides.get("description", default["description"]),
        }
        identifier = SceneIdentifier(
            model=config.downloader.scene_identify.model or config.llm.model,
            api_key=config.downloader.scene_identify.api_key or config.llm.api_key,
            base_url=config.downloader.scene_identify.base_url or config.llm.base_url,
            proxy=config.get_stage_proxy_for_client("scene_identify") or "",
        )
        request = identifier.build_detect_scene_llm_request(
            title=effective_input["title"],
            description=effective_input["description"],
        )
    elif stage == "video_info_translate":
        default = _DEFAULT_PREVIEW_INPUTS["video_info_translate"]
        effective_input = {
            "title": overrides.get("title", default["title"]),
            "description": overrides.get("description", default["description"]),
            "tags": overrides.get("tags", default["tags"]),
            "uploader": overrides.get("uploader", default["uploader"]),
            "default_tid": overrides.get("default_tid", default["default_tid"]),
        }
        translator = VideoInfoTranslator(
            model=config.downloader.video_info_translate.model or config.llm.model,
            api_key=config.downloader.video_info_translate.api_key or config.llm.api_key,
            base_url=config.downloader.video_info_translate.base_url or config.llm.base_url,
            proxy=config.get_stage_proxy_for_client("video_info_translate") or "",
        )
        request = translator.build_translate_llm_request(
            title=effective_input["title"],
            description=effective_input["description"],
            tags=effective_input["tags"],
            uploader=effective_input["uploader"],
            default_tid=effective_input["default_tid"],
        )
    else:
        raise ValueError(f"未知的 Prompt 预览阶段: {stage}")

    return {
        "stage": stage,
        "effective_input": effective_input,
        "request": _sanitize_request(request),
        "runtime": {
            "model": request.get("model", ""),
            "temperature": request.get("temperature"),
            "base_url": request.get("base_url", ""),
            "proxy": request.get("proxy", ""),
        },
    }


def _run_version_command(command: List[str]) -> Dict[str, Any]:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        first_line = (result.stdout or result.stderr).splitlines()[0] if (result.stdout or result.stderr) else ""
        return {"available": True, "command": " ".join(command), "version": first_line}
    except FileNotFoundError:
        return {"available": False, "command": " ".join(command), "error": "命令不存在"}
    except subprocess.CalledProcessError as exc:
        return {"available": False, "command": " ".join(command), "error": exc.stderr or str(exc)}


def _ensure_sample_audio() -> Path:
    sample_dir = Path(tempfile.gettempdir()) / "vat_test_center_assets"
    sample_dir.mkdir(parents=True, exist_ok=True)
    audio_path = sample_dir / "sample_tone.wav"
    if audio_path.exists():
        return audio_path

    framerate = 16000
    duration_sec = 1.2
    frequency = 440.0
    amplitude = 12000
    with wave.open(str(audio_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(framerate)
        for i in range(int(framerate * duration_sec)):
            sample = int(amplitude * math.sin(2 * math.pi * frequency * i / framerate))
            wav_file.writeframes(struct.pack("<h", sample))
    return audio_path


def _ensure_sample_video() -> Optional[Path]:
    if not shutil.which("ffmpeg"):
        return None
    sample_dir = Path(tempfile.gettempdir()) / "vat_test_center_assets"
    sample_dir.mkdir(parents=True, exist_ok=True)
    video_path = sample_dir / "sample_clip.mp4"
    if video_path.exists():
        return video_path

    audio_path = _ensure_sample_audio()
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=640x360:d=1.2",
        "-i",
        str(audio_path),
        "-shortest",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(video_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return video_path


def run_ffmpeg_check() -> Dict[str, Any]:
    ffmpeg = _run_version_command(["ffmpeg", "-version"])
    ffprobe = _run_version_command(["ffprobe", "-version"])
    sample_video = None
    sample_info = None
    audio_extract = {"ok": False}

    if ffmpeg["available"]:
        sample_video = _ensure_sample_video()
    if sample_video and ffprobe["available"]:
        sample_info = probe_media_info(sample_video)
        sample_audio = sample_video.with_suffix(".extracted.wav")
        extract_audio_ffmpeg(sample_video, sample_audio)
        audio_extract = {"ok": True, "path": str(sample_audio), "size": sample_audio.stat().st_size}

    return {
        "ok": ffmpeg["available"] and ffprobe["available"],
        "ffmpeg": ffmpeg,
        "ffprobe": ffprobe,
        "hwaccels": _run_ffmpeg_list_command(["ffmpeg", "-hide_banner", "-hwaccels"]),
        "nvenc_encoders": _run_ffmpeg_list_command(["ffmpeg", "-hide_banner", "-encoders"]),
        "sample_video": str(sample_video) if sample_video else "",
        "sample_info": sample_info,
        "audio_extract": audio_extract,
    }


def _run_ffmpeg_list_command(command: List[str]) -> Dict[str, Any]:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
        if command[-1] == "-encoders":
            lines = [line for line in lines if "nvenc" in line.lower()]
        return {"ok": True, "command": " ".join(command), "lines": lines[:80]}
    except Exception as exc:
        return {"ok": False, "command": " ".join(command), "error": str(exc)}


def _is_oom_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "out of memory" in message or "oom" in message or "cuda error 2" in message


def _monitor_gpu_memory(gpu_id: Optional[int], stop_event: threading.Event, samples: List[int]) -> None:
    if gpu_id is None:
        return
    while not stop_event.is_set():
        try:
            info = get_gpu_info(gpu_id)
            if info is not None:
                samples.append(info.memory_used_mb)
        except Exception:
            pass
        stop_event.wait(0.2)


def _run_with_gpu_memory_monitor(gpu_id: Optional[int], func):
    baseline = None
    peak_used_mb = None
    stop_event = threading.Event()
    samples: List[int] = []
    if gpu_id is not None:
        try:
            info = get_gpu_info(gpu_id)
            if info is not None:
                baseline = info.memory_used_mb
        except Exception:
            baseline = None
        monitor = threading.Thread(
            target=_monitor_gpu_memory,
            args=(gpu_id, stop_event, samples),
            daemon=True,
        )
        monitor.start()
    else:
        monitor = None

    try:
        result = func()
        return result, {
            "baseline_used_mb": baseline,
            "peak_used_mb": max(samples) if samples else baseline,
            "delta_peak_mb": (max(samples) - baseline) if samples and baseline is not None else None,
        }
    finally:
        stop_event.set()
        if monitor is not None:
            monitor.join(timeout=1.0)


def _resolve_video_probe_path(video_id: str = "", path: str = "") -> Path:
    if path:
        resolved = Path(path).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"文件不存在: {resolved}")
        return resolved
    if not video_id:
        raise ValueError("必须提供 video_id 或 path")

    config = get_web_config()
    db = get_db()
    video = db.get_video(video_id)
    if not video:
        raise ValueError(f"视频不存在: {video_id}")
    video_dir = db.storage.video_dir(video.id)
    candidates = [video_dir / "final.mp4"]
    candidates.extend(video_dir.glob("original.*"))
    candidates.extend(path for path in video_dir.iterdir() if path.is_file() and not path.name.startswith("translated."))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"未找到视频文件: {video_id}")


def run_video_probe(video_id: str = "", path: str = "") -> Dict[str, Any]:
    video_path = _resolve_video_probe_path(video_id=video_id, path=path)
    media_info = probe_media_info(video_path)
    return {
        "ok": media_info is not None,
        "path": str(video_path),
        "media_info": media_info,
    }


def run_whisper_check() -> Dict[str, Any]:
    config = get_web_config()
    sample_audio = _ensure_sample_audio()
    sample_video = _ensure_sample_video()

    gpu_error = ""
    gpus: List[Dict[str, Any]] = []
    try:
        gpus = [gpu.__dict__ for gpu in get_available_gpus()]
    except Exception as exc:
        gpu_error = str(exc)

    model_source = {
        "repo_id": resolve_faster_whisper_repo_id(config.asr.model),
        "download_root": config.get_whisper_models_dir(),
        "local_cache_available": has_local_whisper_cache(config.asr.model, config.get_whisper_models_dir()),
        "huggingface_accessible": can_access_huggingface(timeout_seconds=5.0),
        "hf_token_present": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
    }

    runtime_config = {
        "model": config.asr.model,
        "language": config.asr.language,
        "device": config.asr.device,
        "compute_type": config.asr.compute_type,
        "vad_filter": config.asr.vad_filter,
        "beam_size": config.asr.beam_size,
        "enable_chunked": config.asr.enable_chunked,
        "chunk_length_sec": config.asr.chunk_length_sec,
        "chunk_overlap_sec": config.asr.chunk_overlap_sec,
        "chunk_concurrency": config.asr.chunk_concurrency,
    }

    whisper = WhisperASR(
        model_name=config.asr.model,
        device=config.asr.device,
        compute_type=config.asr.compute_type,
        language=config.asr.language,
        vad_filter=config.asr.vad_filter,
        beam_size=config.asr.beam_size,
        download_root=config.get_whisper_models_dir(),
        word_timestamps=config.asr.word_timestamps,
        condition_on_previous_text=config.asr.condition_on_previous_text,
        temperature=config.asr.temperature,
        compression_ratio_threshold=config.asr.compression_ratio_threshold,
        log_prob_threshold=config.asr.log_prob_threshold,
        no_speech_threshold=config.asr.no_speech_threshold,
        initial_prompt=config.asr.initial_prompt,
        repetition_penalty=config.asr.repetition_penalty,
        hallucination_silence_threshold=config.asr.hallucination_silence_threshold,
        vad_threshold=config.asr.vad_threshold,
        vad_min_speech_duration_ms=config.asr.vad_min_speech_duration_ms,
        vad_max_speech_duration_s=config.asr.vad_max_speech_duration_s,
        vad_min_silence_duration_ms=config.asr.vad_min_silence_duration_ms,
        vad_speech_pad_ms=config.asr.vad_speech_pad_ms,
        enable_chunked=config.asr.enable_chunked,
        chunk_length_sec=config.asr.chunk_length_sec,
        chunk_overlap_sec=config.asr.chunk_overlap_sec,
        chunk_concurrency=config.asr.chunk_concurrency,
        use_pipeline=config.asr.use_pipeline,
        enable_diarization=config.asr.enable_diarization,
        enable_punctuation=config.asr.enable_punctuation,
        pipeline_batch_size=config.asr.pipeline_batch_size,
        pipeline_chunk_length=config.asr.pipeline_chunk_length,
        num_speakers=config.asr.num_speakers,
        min_speakers=config.asr.min_speakers,
        max_speakers=config.asr.max_speakers,
        allow_cpu_fallback=config.gpu.allow_cpu_fallback,
        min_free_memory_mb=config.gpu.min_free_memory_mb,
    )

    load_start = time.perf_counter()
    try:
        _, load_memory = _run_with_gpu_memory_monitor(whisper.gpu_id, whisper._ensure_model_loaded)
        load_result = {
            "ok": True,
            "duration_ms": int((time.perf_counter() - load_start) * 1000),
            "model_loaded": whisper.model is not None,
            "model_class": whisper.model.__class__.__name__ if whisper.model is not None else "",
            "memory": load_memory,
        }
    except Exception as exc:
        return {
            "ok": False,
            "runtime_config": runtime_config,
            "model_source": model_source,
            "gpu": {
                "cuda_available": is_cuda_available(),
                "selected_device": whisper.device,
                "selected_gpu_id": whisper.gpu_id,
                "inventory": gpus,
                "detection_error": gpu_error,
            },
            "sample_audio": str(sample_audio),
            "sample_video": str(sample_video) if sample_video else "",
            "load": {
                "ok": False,
                "error": str(exc),
                "oom": _is_oom_error(exc),
                "duration_ms": int((time.perf_counter() - load_start) * 1000),
            },
            "transcription": {"ok": False, "error": "模型加载失败，未执行最小转录", "oom": False},
        }

    extraction_result = {"ok": False}
    if sample_video and Path(sample_video).exists():
        extracted_audio = Path(tempfile.gettempdir()) / "vat_test_center_assets" / "sample_clip.whisper.wav"
        try:
            extract_audio_ffmpeg(Path(sample_video), extracted_audio)
            extraction_result = {"ok": True, "path": str(extracted_audio), "size": extracted_audio.stat().st_size}
        except Exception as exc:
            extraction_result = {"ok": False, "error": str(exc)}

    start = time.perf_counter()
    try:
        result, transcription_memory = _run_with_gpu_memory_monitor(
            whisper.gpu_id,
            lambda: whisper.asr_audio(sample_audio, language=config.asr.language),
        )
        duration_ms = int((time.perf_counter() - start) * 1000)
    except Exception as exc:
        duration_ms = int((time.perf_counter() - start) * 1000)
        return {
            "ok": False,
            "runtime_config": runtime_config,
            "model_source": model_source,
            "gpu": {
                "cuda_available": is_cuda_available(),
                "selected_device": whisper.device,
                "selected_gpu_id": whisper.gpu_id,
                "inventory": gpus,
                "detection_error": gpu_error,
            },
            "sample_audio": str(sample_audio),
            "sample_video": str(sample_video) if sample_video else "",
            "sample_video_audio_extract": extraction_result,
            "load": load_result,
            "transcription": {
                "ok": False,
                "duration_ms": duration_ms,
                "error": str(exc),
                "oom": _is_oom_error(exc),
                "segments": 0,
                "preview": [],
            },
        }
    segment_preview = [
        {
            "text": segment.text,
            "start_time": segment.start_time,
            "end_time": segment.end_time,
        }
        for segment in result.segments[:5]
    ]
    return {
        "ok": True,
        "runtime_config": runtime_config,
        "model_source": model_source,
        "gpu": {
            "cuda_available": is_cuda_available(),
            "selected_device": whisper.device,
            "selected_gpu_id": whisper.gpu_id,
            "inventory": gpus,
            "detection_error": gpu_error,
        },
        "sample_audio": str(sample_audio),
        "sample_video": str(sample_video) if sample_video else "",
        "sample_video_audio_extract": extraction_result,
        "load": load_result,
        "transcription": {
            "ok": True,
            "duration_ms": duration_ms,
            "segments": len(result.segments),
            "preview": segment_preview,
            "oom": False,
            "memory": transcription_memory,
        },
    }
