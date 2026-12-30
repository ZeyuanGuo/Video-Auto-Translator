"""下载器 helper 契约测试。"""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from vat.downloaders.base import BaseDownloader
from vat.downloaders.direct_url import DirectURLDownloader
from vat.downloaders.local import LocalImporter, generate_content_based_id
from vat.downloaders.youtube import (
    VideoInfoResult,
    YtDlpLogger,
    is_upcoming_event_error,
    is_video_permanently_unavailable,
)


class TestLocalImporterHelpers:
    def test_generate_content_based_id_is_stable(self, tmp_path):
        video = tmp_path / "sample.mp4"
        video.write_bytes(b"abc123")

        assert generate_content_based_id(video) == generate_content_based_id(video)

    def test_validate_source_accepts_supported_video_file(self, tmp_path):
        video = tmp_path / "sample.mp4"
        video.write_bytes(b"abc")

        assert LocalImporter().validate_source(str(video)) is True

    def test_validate_source_rejects_unsupported_extension(self, tmp_path):
        video = tmp_path / "sample.txt"
        video.write_text("abc", encoding="utf-8")

        assert LocalImporter().validate_source(str(video)) is False


class TestDirectUrlHelpers:
    def test_guess_extension_prefers_url_suffix(self):
        downloader = DirectURLDownloader()
        resp = SimpleNamespace(headers={"content-type": "video/webm"})

        assert downloader._guess_extension("https://cdn.example.com/video.mkv", resp) == ".mkv"

    def test_guess_extension_falls_back_to_content_type(self):
        downloader = DirectURLDownloader()
        resp = SimpleNamespace(headers={"content-type": "video/webm"})

        assert downloader._guess_extension("https://cdn.example.com/download", resp) == ".webm"

    def test_title_from_url_uses_filename_stem(self):
        assert DirectURLDownloader._title_from_url("https://cdn.example.com/path/video-name.mp4") == "video-name"

    def test_title_from_url_returns_empty_for_generic_name(self):
        assert DirectURLDownloader._title_from_url("https://cdn.example.com/download") == ""

    def test_download_requires_shared_lock_database(self, tmp_path):
        downloader = DirectURLDownloader()

        with pytest.raises(RuntimeError, match="lock_db_path"):
            downloader.download("https://cdn.example.com/video.mp4", tmp_path)

    def test_download_writes_part_then_atomically_replaces_output(self, tmp_path, monkeypatch):
        class _Response:
            headers = {"content-type": "video/mp4", "content-length": "6"}

            def raise_for_status(self):
                return None

            def iter_content(self, chunk_size):
                assert chunk_size == 65536
                return [b"abc", b"123"]

            def close(self):
                return None

        class _Lock:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        monkeypatch.setattr("vat.downloaders.direct_url.resource_lock", lambda **kwargs: _Lock())
        class _Session:
            trust_env = True
            proxies = {}

            def get(self, *args, **kwargs):
                return _Response()

            def close(self):
                return None

        monkeypatch.setattr("requests.Session", _Session)
        monkeypatch.setattr(
            DirectURLDownloader,
            "probe_video_metadata",
            staticmethod(lambda _path: {"duration": 1}),
        )

        result = DirectURLDownloader(lock_db_path=str(tmp_path / "db.sqlite")).download(
            "https://cdn.example.com/video.mp4", tmp_path
        )

        assert result["video_path"].read_bytes() == b"abc123"
        assert not (tmp_path / "original.mp4.part").exists()

    def test_download_removes_stale_original_extension(self, tmp_path, monkeypatch):
        # _find_video_file() checks original.mp4 before original.webm.  A
        # successful format switch must therefore remove the previous source.
        stale = tmp_path / "original.mp4"
        stale.write_bytes(b"old-source")

        class _Response:
            headers = {"content-type": "video/webm", "content-length": "3"}

            def raise_for_status(self):
                return None

            def iter_content(self, chunk_size):
                return [b"new"]

            def close(self):
                return None

        class _Lock:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        monkeypatch.setattr("vat.downloaders.direct_url.resource_lock", lambda **kwargs: _Lock())

        class _Session:
            trust_env = True
            proxies = {}

            def get(self, *args, **kwargs):
                return _Response()

            def close(self):
                return None

        monkeypatch.setattr("requests.Session", _Session)
        monkeypatch.setattr(
            DirectURLDownloader,
            "probe_video_metadata",
            staticmethod(lambda _path: {"duration": 1}),
        )

        result = DirectURLDownloader(lock_db_path=str(tmp_path / "db.sqlite")).download(
            "https://cdn.example.com/download", tmp_path
        )

        assert result["video_path"].name == "original.webm"
        assert result["video_path"].read_bytes() == b"new"
        assert not stale.exists()

    def test_download_retries_next_proxy_candidate_on_request_error(self, tmp_path, monkeypatch):
        class _Response:
            headers = {"content-type": "video/mp4", "content-length": "6"}

            def __init__(self, failed=False):
                self.failed = failed

            def raise_for_status(self):
                if self.failed:
                    raise requests.ConnectionError("proxy unavailable")

            def iter_content(self, chunk_size):
                assert chunk_size == 65536
                return [b"abc", b"123"]

            def close(self):
                return None

        class _Lock:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        monkeypatch.setattr("vat.downloaders.direct_url.resource_lock", lambda **kwargs: _Lock())
        calls = []

        class _Session:
            def __init__(self):
                self.trust_env = True
                self.proxies = {}

            def get(self, *args, **kwargs):
                calls.append(self.proxies.get("http", ""))
                return _Response(failed=len(calls) == 1)

            def close(self):
                return None

        monkeypatch.setattr("requests.Session", _Session)
        monkeypatch.setattr(
            DirectURLDownloader,
            "probe_video_metadata",
            staticmethod(lambda _path: {"duration": 1}),
        )

        result = DirectURLDownloader(
            proxy_candidates=["http://bad:1", "http://good:2"],
            lock_db_path=str(tmp_path / "db.sqlite"),
        ).download("https://cdn.example.com/video.mp4", tmp_path)

        assert calls == ["http://bad:1", "http://good:2"]
        assert result["video_path"].read_bytes() == b"abc123"


class TestYoutubeHelperContracts:
    def test_video_info_result_properties(self):
        ok = VideoInfoResult(status="ok", info={"upload_date": "20250101"})
        unavailable = VideoInfoResult(status="unavailable", error_message="private")

        assert ok.ok is True
        assert ok.upload_date == "20250101"
        assert unavailable.is_unavailable is True
        assert unavailable.upload_date is None

    def test_is_upcoming_event_error_detects_premiere_messages(self):
        assert is_upcoming_event_error("This live event will begin in 2 hours") is True
        assert is_upcoming_event_error("normal error") is False

    def test_is_video_permanently_unavailable_detects_private_removed(self):
        assert is_video_permanently_unavailable("This video is private") is True
        assert is_video_permanently_unavailable("Connection reset by peer") is False

    def test_ytdlp_logger_downgrades_permanent_unavailable_errors_to_debug(self, monkeypatch):
        from vat.downloaders import youtube as youtube_module

        calls = []
        monkeypatch.setattr(youtube_module.logger, "debug", lambda msg: calls.append(("debug", msg)))
        monkeypatch.setattr(youtube_module.logger, "error", lambda msg: calls.append(("error", msg)))

        YtDlpLogger().error(
            "ERROR: [youtube] demo123: Join this channel to get access to members-only content"
        )

        assert calls == [(
            "debug",
            "ERROR: [youtube] demo123: Join this channel to get access to members-only content",
        )]

    def test_ytdlp_logger_keeps_non_unavailable_errors_at_error_level(self, monkeypatch):
        from vat.downloaders import youtube as youtube_module

        calls = []
        monkeypatch.setattr(youtube_module.logger, "debug", lambda msg: calls.append(("debug", msg)))
        monkeypatch.setattr(youtube_module.logger, "error", lambda msg: calls.append(("error", msg)))

        YtDlpLogger().error("ERROR: [youtube] demo123: HTTP Error 429: Too Many Requests")

        assert calls == [("error", "ERROR: [youtube] demo123: HTTP Error 429: Too Many Requests")]

    def test_ytdlp_logger_treats_python_deprecation_as_warning(self, monkeypatch):
        from vat.downloaders import youtube as youtube_module

        calls = []
        monkeypatch.setattr(youtube_module.logger, "warning", lambda msg: calls.append(("warning", msg)))
        monkeypatch.setattr(youtube_module.logger, "error", lambda msg: calls.append(("error", msg)))

        logger_adapter = YtDlpLogger()
        logger_adapter.error("Deprecated Feature: Support for Python version 3.10 has been deprecated")

        assert calls == [(
            "warning",
            "Deprecated Feature: Support for Python version 3.10 has been deprecated",
        )]
        assert logger_adapter.last_error == ""


class TestBaseDownloaderProbeVideoMetadata:
    def test_probe_video_metadata_parses_ffprobe_json(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *args, **kwargs: SimpleNamespace(stdout="""
            {
              "format": {"duration": "12.5", "size": "1024", "bit_rate": "800000"},
              "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080, "r_frame_rate": "30000/1001"},
                {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2}
              ]
            }
            """),
        )

        info = BaseDownloader.probe_video_metadata(tmp_path / "video.mp4")

        assert info["duration"] == 12.5
        assert info["video"]["codec"] == "h264"
        assert info["audio"]["codec"] == "aac"

    def test_probe_video_metadata_returns_none_when_ffprobe_missing(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError("ffprobe missing")),
        )

        assert BaseDownloader.probe_video_metadata(tmp_path / "video.mp4") is None
