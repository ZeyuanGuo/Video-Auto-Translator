"""
config.py 单元测试

测试配置加载、字段默认值、新增字段（download_delay 等）。
"""
import os

import pytest
from vat.config import (
    Config, YouTubeDownloaderConfig, GPUConfig, DownloaderConfig, ConcurrencyConfig,
    DIRECT_PROXY_SENTINEL,
)


def _minimal_config_dict(**overrides):
    """构造最小化但完整的配置字典，用于 Config.from_dict"""
    data = {
        'storage': {
            'work_dir': '/tmp/work',
            'output_dir': '/tmp/output',
            'database_path': '/tmp/db.db',
            'models_dir': '/tmp/models',
            'resource_dir': 'resources',
            'fonts_dir': 'fonts',
            'subtitle_style_dir': 'styles',
            'cache_dir': '/tmp/cache',
        },
        'downloader': {'youtube': {'format': 'best', 'max_workers': 1}},
        'asr': {
            'backend': 'faster-whisper', 'model': 'large-v3', 'language': 'ja',
            'device': 'auto', 'compute_type': 'float16', 'vad_filter': False,
            'beam_size': 5, 'models_subdir': 'whisper', 'word_timestamps': True,
            'condition_on_previous_text': False, 'temperature': [0.0],
            'compression_ratio_threshold': 2.4, 'log_prob_threshold': -1.0,
            'no_speech_threshold': 0.6, 'initial_prompt': '',
            'repetition_penalty': 1.0, 'hallucination_silence_threshold': None,
            'vad_threshold': 0.5, 'vad_min_speech_duration_ms': 250,
            'vad_max_speech_duration_s': 30, 'vad_min_silence_duration_ms': 100,
            'vad_speech_pad_ms': 30, 'enable_chunked': False,
            'chunk_length_sec': 300, 'chunk_overlap_sec': 10,
            'chunk_concurrency': 1,
            'split': {
                'enable': True, 'mode': 'sentence',
                'max_words_cjk': 30, 'max_words_english': 15,
                'min_words_cjk': 5, 'min_words_english': 3,
                'model': 'gpt-4', 'enable_chunking': False,
                'chunk_size_sentences': 50, 'chunk_overlap_sentences': 2,
                'chunk_min_threshold': 100, 'chunk_concurrency': 3,
            },
        },
        'translator': {
            'backend_type': 'llm', 'source_language': 'ja',
            'target_language': 'zh-cn', 'skip_translate': False,
            'llm': {
                'model': 'gpt-4', 'enable_reflect': True, 'batch_size': 10,
                'thread_num': 3, 'custom_prompt': '', 'enable_context': True,
                'optimize': {'enable': True, 'custom_prompt': ''},
            },
            'local': {
                'model_filename': 'model.gguf', 'backend': 'sakura',
                'n_gpu_layers': 35, 'context_size': 4096,
            },
        },
        'embedder': {
            'subtitle_formats': ['srt'], 'embed_mode': 'hard',
            'output_container': 'mp4', 'video_codec': 'libx265',
            'audio_codec': 'copy', 'crf': 23, 'preset': 'medium',
            'use_gpu': True, 'subtitle_style': 'default',
        },
        'uploader': {'bilibili': {'cookies_file': '', 'line': 'AUTO', 'threads': 3}},
        'gpu': {'device': 'auto', 'allow_cpu_fallback': False, 'min_free_memory_mb': 2000},
        'concurrency': {'gpu_devices': [0], 'max_concurrent_per_gpu': 1},
        'logging': {'level': 'INFO', 'file': 'vat.log', 'format': '%(message)s'},
        'llm': {'api_key': '', 'base_url': ''},
        'proxy': {'http_proxy': ''},
    }
    # 递归合并 overrides
    def _merge(base, override):
        for k, v in override.items():
            if isinstance(v, dict) and k in base and isinstance(base[k], dict):
                _merge(base[k], v)
            else:
                base[k] = v
    _merge(data, overrides)
    return data


class TestConfigFromDict:
    """Config.from_dict 基本加载"""

    def test_loads_without_error(self):
        config = Config.from_dict(_minimal_config_dict())
        assert config is not None

    def test_split_chunk_concurrency_defaults_and_is_validated(self):
        data = _minimal_config_dict()
        data['asr']['split'].pop('chunk_concurrency')
        config = Config.from_dict(data)
        assert config.asr.split.chunk_concurrency == 3

        data = _minimal_config_dict()
        data['asr']['split']['chunk_concurrency'] = 0
        with pytest.raises(ValueError, match='chunk_concurrency'):
            Config.from_dict(data)

    def test_gpu_config(self):
        config = Config.from_dict(_minimal_config_dict())
        assert config.gpu.device == "auto"
        assert config.gpu.allow_cpu_fallback is False
        assert config.gpu.min_free_memory_mb == 2000

    def test_storage_paths(self):
        config = Config.from_dict(_minimal_config_dict())
        assert config.storage.work_dir == '/tmp/work'
        assert config.storage.database_path == '/tmp/db.db'

    def test_vertex_adc_llm_config_is_available_without_api_key(self):
        config = Config.from_dict(_minimal_config_dict(
            llm={
                'api_key': '',
                'base_url': '',
                'provider': 'vertex_native',
                'auth_mode': 'adc',
                'location': 'global',
                'project_id': 'vertex-490203',
                'credentials_path': '/home/gzy/.ssh/vat_vertex.json',
            }
        ))
        assert config.llm.is_available() is True

    def test_stage_llm_models_fall_back_to_global_model(self):
        config = Config.from_dict(_minimal_config_dict(
            asr={"split": {"model": ""}},
            translator={"llm": {"model": ""}},
            llm={"api_key": "k", "base_url": "https://llm.example/v1", "model": "global-model"},
        ))

        assert config.get_stage_llm_credentials("split")["model"] == "global-model"
        assert config.get_stage_llm_credentials("translate")["model"] == "global-model"

    def test_each_stage_has_its_own_model_and_thinking_level(self):
        config = Config.from_dict(_minimal_config_dict(
            asr={"split": {"model": "splitter", "reasoning_effort": "low"}},
            translator={"llm": {"model": "writer", "optimize": {"model": "checker", "reasoning_effort": "low"}}},
        ))
        chosen = {stage: (lambda item: (item["model"], item["reasoning_effort"]))(config.get_stage_llm_credentials(stage))
                  for stage in ("split", "optimize", "translate")}
        assert chosen == {"split": ("splitter", "low"), "optimize": ("checker", "low"), "translate": ("writer", "")}
        assert config.get_optimize_effective_config()["reasoning_effort"] == "low"

    def test_optimize_inherits_the_thinking_level_of_translation(self):
        config = Config.from_dict(_minimal_config_dict(translator={"llm": {"reasoning_effort": "medium"}}))
        assert config.get_stage_llm_credentials("optimize")["reasoning_effort"] == "medium"

    @pytest.mark.parametrize("overrides", [
        {"asr": {"split": {"reasoning_effort": "lowest"}}},
        {"translator": {"llm": {"reasoning_effort": "lowest"}}},
        {"translator": {"llm": {"optimize": {"reasoning_effort": "lowest"}}}},
        {"llm": {"request_timeout": 3}},
    ])
    def test_wrong_thinking_level_or_timeout_is_refused(self, overrides):
        with pytest.raises(ValueError, match="reasoning_effort|request_timeout"):
            Config.from_dict(_minimal_config_dict(**overrides))

    def test_request_timeout_reaches_the_client(self, monkeypatch):
        from vat.llm.client import _request_timeout
        monkeypatch.setenv("VAT_LLM_REQUEST_TIMEOUT", "")
        Config.from_dict(_minimal_config_dict(llm={"request_timeout": 120}))
        assert _request_timeout().read == 120

    def test_stage_llm_availability_uses_stage_credentials_when_global_is_empty(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        config = Config.from_dict(_minimal_config_dict(
            llm={"api_key": "", "base_url": ""},
            asr={
                "split": {
                    "api_key": "stage-key",
                    "base_url": "https://split.example/v1",
                }
            },
            downloader={
                "video_info_translate": {
                    "api_key": "metadata-key",
                    "base_url": "https://metadata.example/v1",
                }
            },
        ))

        assert config.is_stage_llm_available("split") is True
        assert config.is_stage_llm_available("video_info_translate") is True
        assert config.is_stage_llm_available("translate") is False

    def test_stage_llm_availability_accepts_environment_only_credentials(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example/v1")
        config = Config.from_dict(_minimal_config_dict(
            llm={"api_key": "", "base_url": ""},
        ))
        assert config.is_stage_llm_available("translate") is True

    def test_vertex_stage_api_key_is_available_without_global_api_key(self):
        config = Config.from_dict(_minimal_config_dict(
            llm={
                "api_key": "",
                "base_url": "",
                "provider": "vertex_native",
                "auth_mode": "api_key",
            },
            downloader={
                "video_info_translate": {
                    "api_key": "stage-key",
                    "base_url": "",
                }
            },
        ))

        assert config.is_stage_llm_available("video_info_translate") is True


class TestYouTubeDownloaderConfig:
    """YouTubeDownloaderConfig 字段测试"""

    def test_default_download_delay(self):
        """download_delay 默认值为 0"""
        cfg = YouTubeDownloaderConfig(format='best', max_workers=1)
        assert cfg.download_delay == 0

    def test_explicit_download_delay(self):
        cfg = YouTubeDownloaderConfig(format='best', max_workers=1, download_delay=30)
        assert cfg.download_delay == 30

    def test_default_quality_policy_uses_source_maximum(self):
        cfg = YouTubeDownloaderConfig(format='best', max_workers=1)
        assert cfg.min_height == 0
        assert cfg.require_best_quality is True

    def test_default_duration_gate_rejects_truncated_media(self):
        cfg = YouTubeDownloaderConfig(format='best', max_workers=1)
        assert cfg.min_duration_ratio == 0.9
        assert cfg.duration_tolerance_seconds == 30

    def test_default_cookies_file(self):
        cfg = YouTubeDownloaderConfig(format='best', max_workers=1)
        assert cfg.cookies_file == ""

    def test_default_remote_components(self):
        cfg = YouTubeDownloaderConfig(format='best', max_workers=1)
        assert cfg.remote_components == []

    def test_explicit_remote_components(self):
        cfg = YouTubeDownloaderConfig(
            format='best', max_workers=1,
            remote_components=["ejs:github"],
        )
        assert cfg.remote_components == ["ejs:github"]

    def test_default_subtitle_languages(self):
        cfg = YouTubeDownloaderConfig(format='best', max_workers=1)
        assert cfg.subtitle_languages == ["ja", "zh", "en"]

    def test_download_delay_from_full_config(self):
        """通过 Config.from_dict 加载 download_delay"""
        data = _minimal_config_dict(
            downloader={'youtube': {'format': 'best', 'max_workers': 1, 'download_delay': 15}},
            concurrency={'gpu_devices': [0], 'max_concurrent_per_gpu': 1, 'max_concurrent_downloads': 2}
        )
        config = Config.from_dict(data)
        assert config.downloader.youtube.download_delay == 15
        assert config.concurrency.max_concurrent_downloads == 2

    def test_cookies_from_full_config(self):
        data = _minimal_config_dict(
            downloader={'youtube': {
                'format': 'best', 'max_workers': 1,
                'cookies_file': '/path/to/cookies.txt',
                'remote_components': ['ejs:github'],
            }}
        )
        config = Config.from_dict(data)
        assert config.downloader.youtube.cookies_file == '/path/to/cookies.txt'
        assert config.downloader.youtube.remote_components == ['ejs:github']


class TestConcurrencyConfig:
    def test_default_transfer_limits(self):
        cfg = ConcurrencyConfig(gpu_devices=[0], max_concurrent_per_gpu=1)
        assert cfg.max_concurrent_downloads == 1
        assert cfg.max_concurrent_uploads == 1

    def test_explicit_transfer_limits(self):
        cfg = ConcurrencyConfig(
            gpu_devices=[0],
            max_concurrent_per_gpu=1,
            max_concurrent_downloads=3,
            max_concurrent_uploads=4,
        )
        assert cfg.max_concurrent_downloads == 3
        assert cfg.max_concurrent_uploads == 4


class TestProxyConfig:
    """ProxyConfig 及 get_stage_proxy fallback 链测试"""

    def test_empty_global_proxy_preserves_external_environment(self, monkeypatch):
        """空配置不能把机器/容器已经提供的代理环境变量删掉。"""
        external = {
            "HTTP_PROXY": "http://external-http:8080",
            "HTTPS_PROXY": "http://external-https:8080",
            "http_proxy": "http://external-http-lower:8080",
            "https_proxy": "http://external-https-lower:8080",
        }
        for name, value in external.items():
            monkeypatch.setenv(name, value)

        Config.from_dict(_minimal_config_dict(proxy={"http_proxy": ""}))

        for name, value in external.items():
            assert os.environ.get(name) == value

    def test_configured_proxy_restores_external_environment_when_cleared(self, monkeypatch):
        """Web 重载从配置代理切回空值时应恢复配置前环境。"""
        external = {
            "HTTP_PROXY": "http://external-http:8080",
            "HTTPS_PROXY": "http://external-https:8080",
            "http_proxy": "http://external-http-lower:8080",
            "https_proxy": "http://external-https-lower:8080",
        }
        for name, value in external.items():
            monkeypatch.setenv(name, value)

        Config.from_dict(_minimal_config_dict(proxy={"http_proxy": "http://vat:7890"}))
        assert all(os.environ.get(name) == "http://vat:7890" for name in external)

        Config.from_dict(_minimal_config_dict(proxy={"http_proxy": ""}))

        for name, value in external.items():
            assert os.environ.get(name) == value

    def test_global_only(self):
        """无 override 时所有环节都使用全局代理"""
        config = Config.from_dict(_minimal_config_dict(
            proxy={'http_proxy': 'http://global:7890'}
        ))
        assert config.get_stage_proxy("downloader") == "http://global:7890"
        assert config.get_stage_proxy("translate") == "http://global:7890"
        assert config.get_stage_proxy("optimize") == "http://global:7890"
        assert config.get_stage_proxy("split") == "http://global:7890"
        assert config.get_stage_proxy("scene_identify") == "http://global:7890"

    def test_no_proxy(self):
        """全局代理为空时返回 None"""
        config = Config.from_dict(_minimal_config_dict(
            proxy={'http_proxy': ''}
        ))
        assert config.get_stage_proxy("downloader") is None
        assert config.get_stage_proxy("translate") is None

    def test_downloader_override(self):
        """downloader 独立覆盖"""
        config = Config.from_dict(_minimal_config_dict(
            proxy={'http_proxy': 'http://global:7890', 'downloader': 'http://dl:1111'}
        ))
        assert config.get_stage_proxy("downloader") == "http://dl:1111"
        assert config.get_stage_proxy("translate") == "http://global:7890"

    def test_llm_override_affects_all_llm_stages(self):
        """llm override 影响所有 LLM 环节"""
        config = Config.from_dict(_minimal_config_dict(
            proxy={'http_proxy': 'http://global:7890', 'llm': 'http://llm:2222'}
        ))
        assert config.get_stage_proxy("translate") == "http://llm:2222"
        assert config.get_stage_proxy("optimize") == "http://llm:2222"
        assert config.get_stage_proxy("split") == "http://llm:2222"
        assert config.get_stage_proxy("scene_identify") == "http://llm:2222"
        assert config.get_stage_proxy("video_info_translate") == "http://llm:2222"
        # downloader 不受 llm override 影响
        assert config.get_stage_proxy("downloader") == "http://global:7890"

    def test_stage_override_over_llm(self):
        """环节专属覆盖优先于 llm"""
        config = Config.from_dict(_minimal_config_dict(
            proxy={
                'http_proxy': 'http://global:7890',
                'llm': 'http://llm:2222',
                'translate': 'http://google:3333',
            }
        ))
        assert config.get_stage_proxy("translate") == "http://google:3333"
        assert config.get_stage_proxy("split") == "http://llm:2222"

    def test_optimize_fallback_to_translate(self):
        """optimize fallback: optimize → translate → llm → global"""
        config = Config.from_dict(_minimal_config_dict(
            proxy={
                'http_proxy': 'http://global:7890',
                'translate': 'http://google:3333',
            }
        ))
        # optimize 无专属，fallback 到 translate
        assert config.get_stage_proxy("optimize") == "http://google:3333"

    def test_optimize_own_override(self):
        """optimize 有自己的覆盖时不走 translate"""
        config = Config.from_dict(_minimal_config_dict(
            proxy={
                'http_proxy': 'http://global:7890',
                'translate': 'http://google:3333',
                'optimize': 'http://opt:4444',
            }
        ))
        assert config.get_stage_proxy("optimize") == "http://opt:4444"
        assert config.get_stage_proxy("translate") == "http://google:3333"

    def test_proxy_config_overrides_field(self):
        """ProxyConfig.overrides 正确解析"""
        config = Config.from_dict(_minimal_config_dict(
            proxy={'http_proxy': 'http://g:1', 'llm': 'http://l:2', 'downloader': 'http://d:3'}
        ))
        assert config.proxy.overrides == {'llm': 'http://l:2', 'downloader': 'http://d:3'}

    def test_downloader_proxy_candidates_preserve_order(self):
        config = Config.from_dict(_minimal_config_dict(proxy={
            "http_proxy": "http://global:7890",
            "candidates": {"downloader": ["http://a:1", "http://b:2"]},
        }))
        assert config.get_stage_proxy_candidates("downloader") == ["http://a:1", "http://b:2"]

    def test_proxy_client_route_direct_override_is_safe(self):
        config = Config.from_dict(_minimal_config_dict(proxy={
            "http_proxy": "http://global:7890",
            "translate": "direct",
        }))
        assert config.proxy.get_stage_proxy_for_client("translate") == "__VAT_DIRECT__"

    def test_empty_override_ignored(self):
        """空字符串的 override 被忽略（在 from_dict 中过滤）"""
        config = Config.from_dict(_minimal_config_dict(
            proxy={'http_proxy': 'http://g:1', 'llm': ''}
        ))
        assert 'llm' not in config.proxy.overrides
        assert config.get_stage_proxy("translate") == "http://g:1"

    def test_direct_override_bypasses_global_proxy(self):
        config = Config.from_dict(_minimal_config_dict(
            proxy={"http_proxy": "http://global:7890", "optimize": "direct"}
        ))
        assert config.get_stage_proxy("optimize") is None
        assert config.proxy.is_direct_override("optimize") is True
        assert config.proxy.is_direct_override("translate") is False
        assert config.get_stage_proxy("translate") == "http://global:7890"

    def test_direct_override_bypasses_stage_candidates(self):
        config = Config.from_dict(_minimal_config_dict(proxy={
            "http_proxy": "http://global:7890",
            "downloader": "direct",
            "candidates": {"downloader": ["http://candidate:1"]},
        }))
        assert config.get_stage_proxy_candidates("downloader") == []

    def test_direct_fallback_override_bypasses_stage_candidates(self):
        config = Config.from_dict(_minimal_config_dict(proxy={
            "http_proxy": "http://global:1",
            "llm": "direct",
            "candidates": {"translate": ["http://candidate:1"]},
        }))

        assert config.get_stage_proxy_for_client("translate") == DIRECT_PROXY_SENTINEL
        assert config.get_stage_proxy_candidates("translate") == []

    def test_explicit_direct_is_preserved_through_stage_fallback_chain(self):
        config = Config.from_dict(_minimal_config_dict(
            proxy={"http_proxy": "http://global:7890", "translate": "direct"}
        ))

        assert config.get_stage_proxy_for_client("translate") == "__VAT_DIRECT__"
        assert config.get_stage_proxy_for_client("optimize") == "__VAT_DIRECT__"
        assert config.get_stage_proxy_for_client("split") == "http://global:7890"

    def test_global_direct_is_preserved_for_stage_clients(self):
        config = Config.from_dict(_minimal_config_dict(proxy={"http_proxy": "direct"}))

        assert config.get_stage_proxy("translate") is None
        assert config.get_stage_proxy_for_client("translate") == "__VAT_DIRECT__"

    def test_quoted_empty_uploader_proxy_is_not_literal_url(self):
        config = Config.from_dict(_minimal_config_dict(
            proxy={"http_proxy": "http://global:7890", "uploader": '""'}
        ))
        assert config.get_stage_proxy("uploader") == "http://global:7890"

    def test_uploader_does_not_inherit_llm_proxy(self):
        config = Config.from_dict(_minimal_config_dict(
            proxy={"http_proxy": "http://global:7890", "llm": "http://llm:2222"}
        ))
        assert config.get_stage_proxy("translate") == "http://llm:2222"
        assert config.get_stage_proxy("uploader") == "http://global:7890"


class TestConfigLoadFromFile:
    """从真实配置文件加载"""

    def test_load_default_config(self):
        """default.yaml 应能正常加载且包含新字段"""
        from vat.config import load_config
        config = load_config()
        # download_delay 在 default.yaml 中配置为 30（用户已修改）
        assert config.downloader.youtube.download_delay > 0
        assert isinstance(config.downloader.youtube.cookies_file, str)
        assert isinstance(config.downloader.youtube.remote_components, list)
