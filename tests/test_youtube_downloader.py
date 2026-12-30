"""youtube downloader 行为测试。"""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import tempfile
import shutil
import subprocess
import threading
import time

import pytest
from yt_dlp import YoutubeDL as RealYoutubeDL
from yt_dlp.downloader.dash import DashSegmentsFD

from vat.downloaders.youtube import YouTubeDownloader, YtDlpLogger


@pytest.fixture
def stream_status_probe(monkeypatch):
    responses = []
    calls = []
    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds

    class FakeYoutubeDL:
        def __init__(self, opts):
            self.opts = opts
            calls.append(opts)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            cookiefile = self.opts.get("cookiefile")
            if cookiefile:
                Path(cookiefile).write_text("# updated isolated cookie jar\n", encoding="utf-8")
            return False

        def extract_info(self, _url, download=False):
            assert download is False
            assert self.opts["skip_download"] is True
            assert self.opts["ignore_no_formats_error"] is True
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        def download(self, _urls):
            pytest.fail("直播状态探测不应下载媒体")

    monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
    monkeypatch.setattr("vat.downloaders.youtube.time.sleep", sleep)
    monkeypatch.setattr("vat.downloaders.youtube.time.monotonic", lambda: clock[0])
    return responses, calls


def _write_decodable_video(path, color):
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("需要系统 ffmpeg/ffprobe 来生成直播残片回归样本")

    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", f"color=c={color}:s=32x32:r=1", "-t", "1", "-an",
            "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-y", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert probe.stdout.strip() == "video"


class TestWaitForStreamEnd:
    @pytest.mark.parametrize("live_status", ["post_live", "was_live"])
    @pytest.mark.parametrize("formats", [[], [{
        "format_id": "sb0", "url": "https://example.invalid/storyboard",
        "ext": "mhtml", "protocol": "mhtml", "vcodec": "none", "acodec": "none",
    }]])
    def test_metadata_probe_accepts_replay_without_media_formats(self, monkeypatch, stream_status_probe, live_status, formats):
        calls = []
        metadata = {
            "id": "abc123def45", "title": "Replay", "extractor": "youtube",
            "live_status": live_status, "duration": 6934, "formats": formats,
        }

        class MetadataYoutubeDL(RealYoutubeDL):
            def __init__(self, opts):
                calls.append(opts)
                super().__init__(opts)

            def extract_info(self, _url, download=False):
                assert download is False
                return self.process_ie_result(deepcopy(metadata), download=False)

            def download(self, _urls):
                pytest.fail("直播状态探测不应下载媒体")

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", MetadataYoutubeDL)
        downloader = YouTubeDownloader()
        downloader._wait_for_stream_end("https://www.youtube.com/watch?v=abc123def45", "abc123def45")

        assert len(calls) == 1
        assert calls[0]["skip_download"] is True
        assert calls[0]["ignore_no_formats_error"] is True
        assert "format" not in calls[0]

    @pytest.mark.parametrize("end_status", ["post_live", "was_live"])
    def test_waits_until_live_stream_has_explicitly_ended(self, stream_status_probe, end_status):
        responses, calls = stream_status_probe
        responses.extend([
            {"live_status": "is_live", "is_live": True},
            {"live_status": end_status, "is_live": False},
        ])
        YouTubeDownloader()._wait_for_stream_end("https://www.youtube.com/watch?v=abc123def45", "abc123def45")
        assert len(calls) == 2

    @pytest.mark.parametrize("unconfirmed", [
        None, {}, {"duration": 6934, "is_live": False},
        {"live_status": "unknown"}, {"live_status": "not_live"},
        {"live_status": "is_upcoming"},
        {"live_status": "post_live", "is_live": True},
        {"live_status": "was_live", "is_live": True},
    ])
    def test_unknown_or_contradictory_state_does_not_mean_ended(self, stream_status_probe, unconfirmed):
        responses, calls = stream_status_probe
        responses.extend([unconfirmed, {"live_status": "was_live"}])
        YouTubeDownloader()._wait_for_stream_end("https://www.youtube.com/watch?v=abc123def45", "abc123def45")
        assert len(calls) == 2

    @pytest.mark.parametrize("error", [
        "Video unavailable", "This video is private", "This video is members-only",
    ])
    def test_permanently_unavailable_video_fails_immediately(self, stream_status_probe, error):
        responses, calls = stream_status_probe
        failure = RuntimeError(error)
        responses.append(failure)
        with pytest.raises(RuntimeError, match="直播视频永久不可用") as caught:
            YouTubeDownloader()._wait_for_stream_end("https://www.youtube.com/watch?v=abc123def45", "abc123def45")
        assert caught.value.__cause__ is failure
        assert len(calls) == 1

    @pytest.mark.parametrize("availability", ["private", "premium_only", "subscriber_only"])
    def test_restricted_metadata_fails_without_waiting(self, stream_status_probe, availability):
        responses, calls = stream_status_probe
        responses.append({"live_status": "was_live", "availability": availability})
        with pytest.raises(RuntimeError, match="直播视频永久不可用"):
            YouTubeDownloader()._wait_for_stream_end("https://www.youtube.com/watch?v=abc123def45", "abc123def45")
        assert len(calls) == 1

    def test_upcoming_event_error_is_not_permanent(self, stream_status_probe):
        responses, calls = stream_status_probe
        responses.extend([
            RuntimeError("Video unavailable. This live event will begin in 2 hours"),
            {"live_status": "was_live"},
        ])
        YouTubeDownloader()._wait_for_stream_end("https://www.youtube.com/watch?v=abc123def45", "abc123def45")
        assert len(calls) == 2

    def test_rotates_candidates_and_isolates_cookie_jars(self, stream_status_probe, tmp_path):
        responses, calls = stream_status_probe
        responses.extend([RuntimeError("HTTP Error 502: Bad Gateway"), None, {"live_status": "was_live"}])
        source_cookie = tmp_path / "cookies.txt"
        source_content = "# Netscape HTTP Cookie File\n"
        source_cookie.write_text(source_content, encoding="utf-8")
        downloader = YouTubeDownloader(
            proxy="http://first:1", proxy_candidates=["http://first:1", "http://second:2"],
            cookies_file=str(source_cookie), remote_components=["ejs:github"],
        )
        downloader._wait_for_stream_end("https://www.youtube.com/watch?v=abc123def45", "abc123def45")

        assert [opts["proxy"] for opts in calls] == ["http://first:1", "http://second:2", "http://first:1"]
        assert downloader.proxy == "http://first:1"
        assert all(opts["remote_components"] == ["ejs:github"] for opts in calls)
        assert all("mweb" in opts["extractor_args"]["youtube"]["player_client"] for opts in calls)
        cookie_paths = [opts["cookiefile"] for opts in calls]
        assert len(set(cookie_paths)) == 3
        assert all(path != str(source_cookie) and not Path(path).exists() for path in cookie_paths)
        assert source_cookie.read_text(encoding="utf-8") == source_content

    def test_broken_route_does_not_delay_the_end_of_a_stream(self, stream_status_probe, monkeypatch):
        """坏线路上查不到状态时马上换下一条，查得到的那条线路下次接着用。"""
        responses, calls = stream_status_probe
        responses.extend([RuntimeError("EOF occurred in violation of protocol"), {"live_status": None},
                          {"live_status": "is_live", "is_live": True}, {"live_status": "post_live"}])
        waits = []
        monkeypatch.setattr("vat.downloaders.youtube.time.sleep", waits.append)
        YouTubeDownloader(proxy_candidates=["a", "b", "c"])._wait_for_stream_end(
            "https://www.youtube.com/watch?v=abc123def45", "abc123def45")
        assert [opts["proxy"] for opts in calls] == ["a", "b", "c", "c"]
        assert len(waits) == 2

    def test_explicit_direct_keeps_environment_proxy_disabled(self, stream_status_probe, tmp_path):
        responses, calls = stream_status_probe
        responses.append({"live_status": "was_live"})
        downloader = YouTubeDownloader(trust_env=False)
        downloader._wait_for_stream_end("https://www.youtube.com/watch?v=abc123def45", "abc123def45")

        assert calls[0]["proxy"] == ""
        media_opts = downloader._get_ydl_opts(tmp_path)
        assert media_opts["format"] == downloader.video_format
        assert "ignore_no_formats_error" not in media_opts
        assert "skip_download" not in media_opts

    def test_candidates_only_uses_first_candidate_for_initial_request(self, tmp_path):
        downloader = YouTubeDownloader(
            proxy_candidates=["http://first:1", "http://second:2"],
        )
        opts = downloader._get_ydl_opts(tmp_path)
        assert opts["proxy"] == "http://first:1"

    def test_direct_route_clears_all_proxy_environment_variables(self, monkeypatch):
        from vat.downloaders.youtube import _without_http_proxy_env

        monkeypatch.setenv("HTTP_PROXY", "http://http-proxy")
        monkeypatch.setenv("ALL_PROXY", "socks5://all-proxy")
        with _without_http_proxy_env():
            assert "HTTP_PROXY" not in __import__("os").environ
            assert "ALL_PROXY" not in __import__("os").environ
        assert __import__("os").environ["HTTP_PROXY"] == "http://http-proxy"
        assert __import__("os").environ["ALL_PROXY"] == "socks5://all-proxy"

    def test_unconfirmed_state_reaches_real_24_hour_gate(self, stream_status_probe, monkeypatch):
        responses, calls = stream_status_probe
        responses.extend([{}] * 23)
        clock = [0.0]
        sleeps = []

        def sleep(seconds):
            sleeps.append(seconds)
            clock[0] += seconds

        monkeypatch.setattr("vat.downloaders.youtube.time.monotonic", lambda: clock[0])
        monkeypatch.setattr("vat.downloaders.youtube.time.sleep", sleep)
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_POLL_INTERVAL_SEC", 3600)
        with pytest.raises(RuntimeError, match="已等待 24.0 小时"):
            YouTubeDownloader()._wait_for_stream_end("https://www.youtube.com/watch?v=abc123def45", "abc123def45")

        assert clock[0] == 24 * 60 * 60
        assert sleeps == [3600] * 24
        assert len(calls) == 23

    def test_sleep_is_limited_to_remaining_budget(self, stream_status_probe, monkeypatch):
        responses, calls = stream_status_probe
        responses.append({})
        clock = [0.0]
        sleeps = []

        def sleep(seconds):
            sleeps.append(seconds)
            clock[0] += seconds

        monkeypatch.setattr("vat.downloaders.youtube.time.monotonic", lambda: clock[0])
        monkeypatch.setattr("vat.downloaders.youtube.time.sleep", sleep)
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_POLL_INTERVAL_SEC", 10)
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_MAX_WAIT_SEC", 15)
        with pytest.raises(RuntimeError, match="停止无限轮询"):
            YouTubeDownloader()._wait_for_stream_end("https://www.youtube.com/watch?v=abc123def45", "abc123def45")
        assert sleeps == [10, 5]
        assert len(calls) == 1

    def test_late_success_is_rejected_and_cookie_copy_cleaned(self, stream_status_probe, monkeypatch, tmp_path):
        responses, calls = stream_status_probe
        responses.append({"live_status": "was_live"})
        clock = iter([0, 0, 1, 16, 16])
        source_cookie = tmp_path / "cookies.txt"
        source_content = "# Netscape HTTP Cookie File\n"
        source_cookie.write_text(source_content, encoding="utf-8")
        monkeypatch.setattr("vat.downloaders.youtube.time.monotonic", lambda: next(clock))
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_MAX_WAIT_SEC", 15)
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_POLL_INTERVAL_SEC", 10)
        with pytest.raises(RuntimeError, match="停止无限轮询"):
            YouTubeDownloader(cookies_file=str(source_cookie))._wait_for_stream_end(
                "https://www.youtube.com/watch?v=abc123def45", "abc123def45"
            )
        assert len(calls) == 1
        assert not Path(calls[0]["cookiefile"]).exists()
        assert source_cookie.read_text(encoding="utf-8") == source_content


class TestGetVideoInfoFallback:
    @pytest.mark.parametrize('live_status', ['is_upcoming', 'post_live'])
    def test_metadata_without_media_formats_keeps_state_and_schedule(self, monkeypatch, live_status):
        metadata = {
            'id': 'abc123def45', 'title': 'Scheduled stream',
            'extractor': 'youtube', 'live_status': live_status,
            'release_timestamp': 1791543600, 'formats': [],
        }

        class MetadataYoutubeDL(RealYoutubeDL):
            def extract_info(self, _url, download=False):
                assert self.params['skip_download'] is True
                assert self.params['ignore_no_formats_error'] is True
                return self.process_ie_result(deepcopy(metadata), download=False)

        monkeypatch.setattr('vat.downloaders.youtube.YoutubeDL', MetadataYoutubeDL)
        result = YouTubeDownloader().get_video_info('https://www.youtube.com/watch?v=abc123def45')

        assert result.ok
        assert result.info['live_status'] == live_status
        assert result.info['release_timestamp'] == 1791543600

    def test_get_video_info_uses_isolated_cookiefile_copy(self, monkeypatch, tmp_path):
        source_cookiefile = tmp_path / "cookies.txt"
        source_cookiefile.write_text(
            "# Netscape HTTP Cookie File\n"
            ".youtube.com\tTRUE\t/\tFALSE\t0\tSID\ttest-cookie\n",
            encoding="utf-8",
        )

        seen_cookiefiles = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                cookiefile = opts.get("cookiefile")
                seen_cookiefiles.append(cookiefile)
                assert cookiefile is not None
                assert cookiefile != str(source_cookiefile)
                assert Path(cookiefile).read_text(encoding="utf-8") == source_cookiefile.read_text(encoding="utf-8")

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, url, download=False):
                return {
                    "id": "test12345678",
                    "title": "Test Title",
                    "description": "Test Description",
                    "duration": 123,
                    "uploader": "Test Uploader",
                    "upload_date": "20250101",
                    "thumbnail": "https://example.com/thumb.jpg",
                    "live_status": "was_live",
                }

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)

        downloader = YouTubeDownloader(cookies_file=str(source_cookiefile))

        result = downloader.get_video_info("https://www.youtube.com/watch?v=test12345678")

        assert result.ok
        assert len(seen_cookiefiles) == 1
        assert not Path(seen_cookiefiles[0]).exists()

    def test_get_video_info_falls_back_to_mweb_when_default_client_needs_reload(self, monkeypatch):
        calls = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                calls.append(opts)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, url, download=False):
                extractor_args = self.opts.get("extractor_args")
                if not extractor_args:
                    raise RuntimeError("ERROR: [youtube] test12345678: The page needs to be reloaded.")
                assert extractor_args == {"youtube": {"player_client": ["mweb"]}}
                return {
                    "id": "test12345678",
                    "title": "Test Title",
                    "description": "Test Description",
                    "duration": 123,
                    "uploader": "Test Uploader",
                    "upload_date": "20250101",
                    "thumbnail": "https://example.com/thumb.jpg",
                    "live_status": "was_live",
                }

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)

        downloader = YouTubeDownloader(
            proxy="http://proxy.local:1080",
            cookies_file=str(Path("/tmp/not-used-cookies.txt")),
            remote_components=["ejs:github"],
        )

        result = downloader.get_video_info("https://www.youtube.com/watch?v=test12345678")

        assert result.ok
        assert result.info["thumbnail"] == "https://example.com/thumb.jpg"
        assert result.info["upload_date"] == "20250101"
        assert len(calls) == 2
        assert "extractor_args" not in calls[0]
        assert calls[1]["extractor_args"] == {"youtube": {"player_client": ["mweb"]}}

    def test_get_video_info_rotates_proxy_on_transient_http_error(self, monkeypatch):
        calls = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                calls.append(opts.get("proxy"))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, _url, download=False):
                if self.opts.get("proxy") == "http://first:1":
                    raise RuntimeError("ERROR: HTTP Error 502: Bad Gateway")
                return {
                    "id": "test12345678",
                    "title": "Test Title",
                    "duration": 123,
                }

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        downloader = YouTubeDownloader(
            proxy="http://first:1",
            proxy_candidates=["http://first:1", "http://second:2"],
        )

        result = downloader.get_video_info("https://www.youtube.com/watch?v=test12345678")

        assert result.ok
        assert calls == ["http://first:1", "http://second:2"]


class TestPlaylistAvailabilityMetadata:
    def test_get_playlist_info_preserves_availability(self, monkeypatch):
        entries = [
            {"id": "restricted", "title": "Ordinary title", "availability": "subscriber_only"},
            {"id": "public", "title": "Public", "availability": "public"},
            {"id": "unknown", "title": "Unknown"},
        ]

        class FakeYoutubeDL:
            def __init__(self, _opts):
                pass

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, _url, download=False, process=True):
                assert download is False
                assert process is False
                return {"id": "UC_test", "entries": entries}

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)

        result = YouTubeDownloader().get_playlist_info(
            "https://www.youtube.com/@channel/streams"
        )

        assert [entry["availability"] for entry in result["entries"]] == [
            "subscriber_only", "public", None,
        ]

    def test_get_playlist_info_uses_bounded_retry_options(self, monkeypatch):
        seen = {}

        class FakeYoutubeDL:
            def __init__(self, opts):
                seen.update(opts)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, _url, download=False, process=True):
                return {"id": "UC_test", "entries": []}

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)

        result = YouTubeDownloader().get_playlist_info(
            "https://www.youtube.com/@channel/streams"
        )

        assert result["id"] == "UC_test"
        assert seen["socket_timeout"] == 30
        assert seen["retries"] == 2
        assert seen["extractor_retries"] == 2

    def test_get_playlist_info_falls_back_to_explicit_direct(self, monkeypatch):
        proxies = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                proxies.append(opts.get("proxy"))
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, _url, download=False, process=True):
                if self.opts.get("proxy"):
                    raise RuntimeError("Incomplete yt initial data")
                return {"id": "UC_direct", "entries": []}

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)

        result = YouTubeDownloader(
            proxy="http://proxy.local:26901",
            proxy_candidates=["http://proxy.local:26901"],
            trust_env=False,
        ).get_playlist_info("https://www.youtube.com/@channel/streams")

        assert result["id"] == "UC_direct"
        assert proxies == ["http://proxy.local:26901", ""]

    def test_get_playlist_info_falls_back_when_extract_returns_none(self, monkeypatch):
        proxies = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                proxies.append(opts.get("proxy"))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, _url, download=False, process=True):
                if self.opts.get("proxy"):
                    return None
                return {"id": "UC_direct", "entries": []}

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)

        result = YouTubeDownloader(
            proxy="http://proxy.local:26901",
            proxy_candidates=["http://proxy.local:26901"],
            trust_env=False,
        ).get_playlist_info("https://www.youtube.com/@channel/streams")

        assert result["id"] == "UC_direct"
        assert proxies == ["http://proxy.local:26901", ""]

    def test_get_playlist_info_rejects_incomplete_initial_data_without_entries(self, monkeypatch):
        calls = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                calls.append(opts.get("proxy"))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, _url, download=False, process=True):
                if self.opts.get("proxy"):
                    self.opts["logger"].warning("Incomplete yt initial data received")
                    return {"id": "UC_proxy", "entries": []}
                return {"id": "UC_direct", "entries": [{"id": "new_video"}]}

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        result = YouTubeDownloader(
            proxy="http://proxy.local:26901",
            proxy_candidates=["http://proxy.local:26901"],
            trust_env=False,
        ).get_playlist_info("https://www.youtube.com/@channel/streams")

        assert result["id"] == "UC_direct"
        assert calls == ["http://proxy.local:26901", ""]

    def test_get_playlist_info_accepts_nonempty_entries_after_warning(self, monkeypatch):
        calls = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                calls.append(opts.get("proxy"))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, _url, download=False, process=True):
                self.opts["logger"].warning("Incomplete yt initial data received. Retrying (1/3)")
                return {"id": "UC_valid", "entries": [{"id": "new_video"}]}

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        result = YouTubeDownloader(proxy="http://proxy.local:26901").get_playlist_info(
            "https://www.youtube.com/@channel/streams"
        )

        assert result["id"] == "UC_valid"
        assert result["entries"][0]["id"] == "new_video"
        assert calls == ["http://proxy.local:26901"]


class TestDownloadPathResilience:
    @pytest.fixture(autouse=True)
    def isolate_transport_media_validation(self, monkeypatch):
        # These fixtures model transport/publishing, not packet timelines.
        # Real media continuity cases live in test_live_integrity.py.
        monkeypatch.setattr("vat.downloaders.youtube.validate_live_media", lambda _path: {})

    def test_download_rejects_unchanged_stale_video_file(self, monkeypatch, tmp_path):
        video_id = "abc123def45"
        stale_path = tmp_path / f"{video_id}.mp4"
        stale_path.write_bytes(b"old-download")

        downloader = YouTubeDownloader(lock_db_path=str(tmp_path / "locks.db"))
        monkeypatch.setattr(
            downloader,
            "_extract_info_with_retry",
            lambda *_args, **_kwargs: {
                "id": video_id,
                "title": "Test Title",
                "description": "Test Description",
                "duration": 123,
                "uploader": "Uploader",
                "upload_date": "20250101",
                "thumbnail": "https://example.com/thumb.jpg",
                "subtitles": {},
                "automatic_captions": {},
            },
        )
        monkeypatch.setattr(downloader, "_download_lock", lambda: nullcontext())
        monkeypatch.setattr(downloader, "_download_with_retry", lambda *_args, **_kwargs: None)

        with pytest.raises(FileNotFoundError, match="找不到视频文件"):
            downloader.download(
                f"https://www.youtube.com/watch?v={video_id}",
                tmp_path,
                download_subs=False,
            )

    def test_live_download_uses_final_vod_available_height(self, monkeypatch, tmp_path):
        video_id = "abc123def45"
        initial_info = {
            "id": video_id,
            "title": "Live",
            "duration": 10,
            "live_status": "is_live",
            "formats": [{"height": 360, "vcodec": "avc1"}],
            "subtitles": {},
            "automatic_captions": {},
        }
        final_info = {
            **initial_info,
            "live_status": "was_live",
            "formats": [{"height": 1080, "vcodec": "avc1"}],
        }
        infos = iter([initial_info, final_info])
        downloader = YouTubeDownloader(lock_db_path=str(tmp_path / "locks.db"))
        monkeypatch.setattr(downloader, "_extract_info_with_retry", lambda *_args, **_kwargs: next(infos))
        monkeypatch.setattr(downloader, "_download_lock", lambda: nullcontext())
        monkeypatch.setattr(
            downloader,
            "_download_live_stream",
            lambda _url, output_dir, _opts, _video_id, _subs, _langs: (
                output_dir.joinpath(f"{video_id}.mp4").write_bytes(b"vod")
            ),
        )

        result = downloader.download(
            f"https://www.youtube.com/watch?v={video_id}",
            tmp_path,
            download_subs=False,
        )

        assert result["metadata"]["available_max_height"] == 1080
        assert result["metadata"]["live_status"] == "was_live"

    def test_replay_seen_after_live_uses_integrity_gate(self, monkeypatch, tmp_path):
        video_id = "abc123def45"
        info = {
            "id": video_id,
            "title": "Replay",
            "description": "description",
            "duration": 12,
            "live_status": "post_live",
            "formats": [{"height": 1080, "vcodec": "avc1"}],
            "subtitles": {},
            "automatic_captions": {},
        }
        checked = []
        downloader = YouTubeDownloader(lock_db_path=str(tmp_path / "locks.db"))
        monkeypatch.setattr(downloader, "_extract_info_with_retry", lambda *_args, **_kwargs: info)
        monkeypatch.setattr(downloader, "_download_lock", lambda: nullcontext())

        def download(_url, _opts, _video_id):
            (tmp_path / f"{video_id}.mp4").write_bytes(b"vod")

        monkeypatch.setattr(downloader, "_download_with_retry", download)
        monkeypatch.setattr(
            "vat.downloaders.youtube.validate_live_media",
            lambda path: checked.append(path),
        )

        downloader.download(
            f"https://www.youtube.com/watch?v={video_id}",
            tmp_path,
            download_subs=False,
        )

        assert checked == [tmp_path / f"{video_id}.mp4"]

    def test_live_download_isolates_cookiefile_per_attempt(self, monkeypatch, tmp_path):
        video_id = "abc123def45"
        source_cookie = tmp_path / "cookies.txt"
        source_cookie.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
        expected_video = tmp_path / "expected.mp4"
        _write_decodable_video(expected_video, "black")
        seen_cookiefiles = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                seen_cookiefiles.append(opts.get("cookiefile"))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def download(self, _urls):
                target = Path(self.opts["outtmpl"].replace("%(id)s", video_id).replace("%(ext)s", "mp4"))
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(expected_video, target)
                return 0

        @contextmanager
        def no_download_lock():
            yield

        downloader = YouTubeDownloader(cookies_file=str(source_cookie))
        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        monkeypatch.setattr(downloader, "_download_lock", no_download_lock)
        monkeypatch.setattr(downloader, "_live_download_has_ended", lambda *_args: True)
        downloader._download_live_stream(
            "https://www.youtube.com/watch?v=abc123def45",
            tmp_path,
            downloader._get_ydl_opts(tmp_path, download_subs=False),
            video_id,
            download_subs=False,
            sub_langs=[],
        )

        assert len(seen_cookiefiles) == 1
        assert seen_cookiefiles[0] != str(source_cookie)
        assert not Path(seen_cookiefiles[0]).exists()

    @pytest.mark.parametrize("state, ended", [
        ({"live_status": "was_live"}, True),
        ({"live_status": "post_live", "is_live": False}, True),
        ({"live_status": "is_live", "is_live": True}, False),
        ({"live_status": "was_live", "is_live": True}, False),
        ({"live_status": "not_live"}, False),
        ({}, False),
        (None, False),
        (RuntimeError("HTTP Error 502: Bad Gateway"), False),
        (RuntimeError("The page needs to be reloaded"), False),
    ])
    def test_completed_live_attempt_requires_explicit_end_state(self, monkeypatch, state, ended):
        calls = []

        class MetadataYoutubeDL:
            def __init__(self, opts):
                calls.append(opts)

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def extract_info(self, _url, download=False):
                assert download is False
                if isinstance(state, Exception):
                    raise state
                return state

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", MetadataYoutubeDL)
        result = YouTubeDownloader._live_download_has_ended("https://www.youtube.com/watch?v=abc123def45", {
            "proxy": "http://first:1", "cookiefile": "/tmp/isolated.txt",
            "remote_components": ["ejs:github"], "socket_timeout": 30,
            "retries": 10, "format": "bestvideo+bestaudio", "live_from_start": True,
            "ignoreerrors": True,
        })

        assert result is ended
        assert calls[0]["proxy"] == "http://first:1"
        assert calls[0]["cookiefile"] == "/tmp/isolated.txt"
        assert calls[0]["skip_download"] is True
        assert calls[0]["ignore_no_formats_error"] is True
        assert "format" not in calls[0]
        assert "live_from_start" not in calls[0]
        assert "ignoreerrors" not in calls[0]

    @pytest.mark.parametrize("failure", ["end_state", "integrity"])
    def test_live_zero_return_rejects_unconfirmed_or_incomplete_media(self, monkeypatch, tmp_path, failure):
        video_id = "abc123def45"
        attempts = []
        wait_calls = []
        states = iter(
            [{"live_status": "is_live", "is_live": True}, {}]
            if failure == "end_state" else [{"live_status": "was_live"}] * 2
        )
        integrity_calls = []
        original_video = tmp_path / f"{video_id}.mp4"
        original_video.write_bytes(b"original")

        class EarlyExitYoutubeDL:
            def __init__(self, opts):
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def extract_info(self, _url, download=False):
                return next(states)

            def download(self, _urls):
                assert original_video.read_bytes() == b"original"
                target = Path(self.opts["outtmpl"].replace("%(id)s", video_id).replace("%(ext)s", "mp4"))
                target.write_bytes(b"truncated-live")
                attempts.append(target.parent)
                return 0

        downloader = YouTubeDownloader()
        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", EarlyExitYoutubeDL)
        monkeypatch.setattr(downloader, "_download_lock", nullcontext)
        monkeypatch.setattr(downloader, "_wait_for_stream_end", lambda *_args: wait_calls.append(True))
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_FROM_START_MAX_RETRIES", 2)
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_FROM_START_RETRY_WAIT", 0)

        def vod_download(_url, opts, _video_id):
            assert original_video.read_bytes() == b"original"
            target = Path(opts["outtmpl"].replace("%(id)s", video_id).replace("%(ext)s", "mp4"))
            target.write_bytes(b"complete-vod")

        monkeypatch.setattr(downloader, "_download_with_retry", vod_download)

        def validate_media(path):
            integrity_calls.append(path)
            if ".live-" in path.parent.name:
                raise RuntimeError("media timeline has a missing fragment")
            return {}

        monkeypatch.setattr("vat.downloaders.youtube.validate_live_media", validate_media)
        downloader._download_live_stream(
            f"https://www.youtube.com/watch?v={video_id}", tmp_path,
            downloader._get_ydl_opts(tmp_path, download_subs=False), video_id, False, [],
        )

        assert len(attempts) == 2
        assert all(not directory.exists() for directory in attempts)
        assert wait_calls == [True]
        assert original_video.read_bytes() == b"complete-vod"
        assert len(integrity_calls) == (1 if failure == "end_state" else 3)

    def test_live_download_rotates_proxy_candidates_between_attempts(self, monkeypatch, tmp_path):
        video_id = "abc123def45"
        seen_proxies = []
        existing_hook = lambda _status: None

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def download(self, _urls):
                seen_proxies.append(self.opts.get("proxy"))
                assert self.opts["live_from_start"] is True
                assert self.opts["skip_unavailable_fragments"] is False
                assert self.opts["socket_timeout"] == 30
                assert self.opts["retries"] == 10
                assert self.opts["fragment_retries"] == 10
                assert "extractor_args" not in self.opts
                assert self.opts["progress_hooks"][0] is existing_hook
                assert len(self.opts["progress_hooks"]) == 2
                if len(seen_proxies) == 1:
                    raise RuntimeError("EOF occurred in violation of protocol")
                target = Path(
                    self.opts["outtmpl"].replace("%(id)s", video_id).replace("%(ext)s", "mp4")
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"complete-live-video")
                return 0

        @contextmanager
        def no_download_lock():
            yield

        downloader = YouTubeDownloader(
            proxy="http://first:1",
            proxy_candidates=["http://first:1", "http://second:2"],
        )
        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        monkeypatch.setattr(downloader, "_download_lock", no_download_lock)
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_FROM_START_MAX_RETRIES", 2)
        monkeypatch.setattr(downloader, "_live_download_has_ended", lambda *_args: True)
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_FROM_START_RETRY_WAIT", 0)
        monkeypatch.setattr("vat.downloaders.youtube.time.sleep", lambda *_args: None)

        opts = downloader._get_ydl_opts(tmp_path, download_subs=False)
        opts["progress_hooks"] = [existing_hook]
        downloader._download_live_stream(
            "https://www.youtube.com/watch?v=abc123def45",
            tmp_path,
            opts,
            video_id,
            download_subs=False,
            sub_langs=[],
        )

        assert seen_proxies == ["http://first:1", "http://second:2"]
        assert opts["progress_hooks"] == [existing_hook]
        assert (tmp_path / f"{video_id}.mp4").read_bytes() == b"complete-live-video"

    @pytest.mark.parametrize("ignoreerrors", [False, True])
    @pytest.mark.parametrize("recovers", [False, True])
    def test_live_download_requires_every_fragment(self, monkeypatch, tmp_path, ignoreerrors, recovers):
        """Exercise real yt-dlp: recover transient errors, never publish gaps."""
        video_id = "abc123def45"
        requests = []
        attempts = []
        wait_calls = []

        class FragmentHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(self.path)
                if self.path == "/missing" and (not recovers or requests.count("/missing") == 1):
                    self.send_error(503 if recovers else 404)
                    return
                payload = b"initial" if self.path == "/initial" else b"tail"
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), FragmentHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"

        class FragmentYoutubeDL(RealYoutubeDL):
            def download(self, _urls):
                attempts.append(dict(self.params))
                target = self.params["outtmpl"]["default"].replace("%(id)s", video_id).replace("%(ext)s", "mp4")
                info = {
                    "url": f"{base_url}/initial", "ext": "mp4",
                    "protocol": "http_dash_segments_generator", "is_from_start": True,
                    "fragments": lambda _ctx: iter(
                        {"url": f"{base_url}/{name}"} for name in ("initial", "missing", "tail")
                    ),
                }
                success, _ = DashSegmentsFD(self, self.params).download(target, info)
                return 0 if success else 1

        downloader = YouTubeDownloader(trust_env=False)
        opts = downloader._get_ydl_opts(tmp_path, download_subs=False)
        opts.update({"socket_timeout": 1, "retries": 1 if recovers else 0, "fragment_retries": 1,
                     "ignoreerrors": ignoreerrors, "skip_unavailable_fragments": True})
        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FragmentYoutubeDL)
        monkeypatch.setattr(downloader, "_download_lock", nullcontext)
        monkeypatch.setattr(downloader, "_live_download_has_ended", lambda *_args: True)
        monkeypatch.setattr(downloader, "_wait_for_stream_end", lambda *_args: wait_calls.append(True))
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_FROM_START_MAX_RETRIES", 2)
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_FROM_START_RETRY_WAIT", 0)

        def vod_download(_url, vod_opts, _video_id):
            assert vod_opts["skip_unavailable_fragments"] is False
            target = Path(vod_opts["outtmpl"].replace("%(id)s", video_id).replace("%(ext)s", "mp4"))
            target.write_bytes(b"complete-vod")

        monkeypatch.setattr(downloader, "_download_with_retry", vod_download)
        try:
            downloader._download_live_stream(
                "https://www.youtube.com/watch?v=abc123def45", tmp_path,
                opts, video_id, download_subs=False, sub_langs=[],
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        assert len(attempts) == (1 if recovers else 2)
        assert requests.count("/initial") == (1 if recovers else 2)
        assert requests.count("/missing") == (2 if recovers else 4)
        assert requests.count("/tail") == (1 if recovers else 0)
        assert wait_calls == ([] if recovers else [True])
        assert all(attempt["socket_timeout"] == 1 and attempt["retries"] == (1 if recovers else 0)
                   and attempt["fragment_retries"] == 1 for attempt in attempts)
        assert opts["skip_unavailable_fragments"] is True
        assert (tmp_path / f"{video_id}.mp4").read_bytes() == (
            b"initialtailtail" if recovers else b"complete-vod"
        )
        assert not list(tmp_path.glob(f".{video_id}.live-*"))

    def test_live_download_retries_403_then_waits_for_vod(self, monkeypatch, tmp_path):
        video_id = "abc123def45"
        attempts = []
        wait_calls = []
        vod_calls = []

        class FakeYoutubeDL:
            def __init__(self, _opts):
                pass

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def download(self, _urls):
                attempts.append(True)
                raise RuntimeError("HTTP Error 403: Forbidden")

        @contextmanager
        def no_download_lock():
            yield

        downloader = YouTubeDownloader()
        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        monkeypatch.setattr(downloader, "_download_lock", no_download_lock)
        monkeypatch.setattr(downloader, "_wait_for_stream_end", lambda *_args: wait_calls.append(True))
        def fake_vod_download(_url, opts, _video_id):
            target = Path(opts["outtmpl"].replace("%(id)s", video_id).replace("%(ext)s", "mp4"))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"vod")
            vod_calls.append(True)

        monkeypatch.setattr(downloader, "_download_with_retry", fake_vod_download)
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_FROM_START_MAX_RETRIES", 2)
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_FROM_START_RETRY_WAIT", 0)
        monkeypatch.setattr("vat.downloaders.youtube.time.sleep", lambda *_args: None)

        downloader._download_live_stream(
            "https://www.youtube.com/watch?v=abc123def45",
            tmp_path,
            downloader._get_ydl_opts(tmp_path, download_subs=False),
            video_id,
            download_subs=False,
            sub_langs=[],
        )

        assert len(attempts) == 2
        assert wait_calls == [True]
        assert vod_calls == [True]

    def test_wait_for_stream_end_has_bounded_timeout(self, monkeypatch):
        downloader = YouTubeDownloader()
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_MAX_WAIT_SEC", 0)
        with pytest.raises(RuntimeError, match="停止无限轮询"):
            downloader._wait_for_stream_end(
                "https://www.youtube.com/watch?v=abc123def45", "abc123def45"
            )

    def test_live_download_retries_nonzero_result_with_decodable_residual(self, monkeypatch, tmp_path):
        video_id = "abc123def45"
        prior_video = tmp_path / f"{video_id}.mp4"
        partial_video = tmp_path / "partial.mp4"
        vod_video = tmp_path / "vod.mp4"
        _write_decodable_video(prior_video, "black")
        _write_decodable_video(partial_video, "red")
        _write_decodable_video(vod_video, "blue")
        prior_bytes = prior_video.read_bytes()
        partial_bytes = partial_video.read_bytes()
        vod_bytes = vod_video.read_bytes()
        attempt_dirs = []
        staged_media = []
        wait_calls = []
        vod_calls = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def download(self, _urls):
                target = Path(
                    self.opts["outtmpl"].replace("%(id)s", video_id).replace("%(ext)s", "mp4")
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(partial_video, target)
                probe = subprocess.run(
                    [shutil.which("ffprobe"), "-v", "error", "-select_streams", "v:0",
                     "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(target)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                assert probe.stdout.strip() == "video"
                assert prior_video.read_bytes() == prior_bytes
                staged_media.append(target.read_bytes())
                attempt_dirs.append(target.parent)
                return 1

        @contextmanager
        def no_download_lock():
            yield

        downloader = YouTubeDownloader()
        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        monkeypatch.setattr(downloader, "_download_lock", no_download_lock)
        monkeypatch.setattr(downloader, "_wait_for_stream_end", lambda *_args: wait_calls.append(True))
        monkeypatch.setattr(
            downloader,
            "_download_with_retry",
            lambda _url, opts, _video_id: (
                vod_calls.append(prior_video.read_bytes())
                or shutil.copyfile(
                    vod_video,
                    Path(opts["outtmpl"].replace("%(id)s", video_id).replace("%(ext)s", "mp4")),
                )
            ),
        )
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_FROM_START_MAX_RETRIES", 2)
        monkeypatch.setattr("vat.downloaders.youtube._LIVE_FROM_START_RETRY_WAIT", 0)
        monkeypatch.setattr("vat.downloaders.youtube.time.sleep", lambda *_args: None)

        downloader._download_live_stream(
            "https://www.youtube.com/watch?v=abc123def45",
            tmp_path,
            downloader._get_ydl_opts(tmp_path, download_subs=False),
            video_id,
            download_subs=False,
            sub_langs=[],
        )

        assert len(attempt_dirs) == 2
        assert staged_media == [partial_bytes, partial_bytes]
        assert all(not path.exists() for path in attempt_dirs)
        assert wait_calls == [True]
        assert vod_calls == [prior_bytes]
        assert prior_video.read_bytes() == vod_bytes

    def test_live_download_promotes_only_successful_staged_media(self, monkeypatch, tmp_path):
        video_id = "abc123def45"
        expected_video = tmp_path / "expected.mp4"
        _write_decodable_video(expected_video, "black")
        expected_bytes = expected_video.read_bytes()
        subtitle_text = "WEBVTT\n\n"
        attempt_dirs = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def download(self, _urls):
                target = Path(
                    self.opts["outtmpl"].replace("%(id)s", video_id).replace("%(ext)s", "mp4")
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(expected_video, target)
                (target.parent / f"{video_id}.ja.vtt").write_text(subtitle_text, encoding="utf-8")
                attempt_dirs.append(target.parent)
                return 0

        @contextmanager
        def no_download_lock():
            yield

        downloader = YouTubeDownloader()
        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        monkeypatch.setattr(downloader, "_download_lock", no_download_lock)

        monkeypatch.setattr(downloader, "_live_download_has_ended", lambda *_args: True)
        downloader._download_live_stream(
            "https://www.youtube.com/watch?v=abc123def45",
            tmp_path,
            downloader._get_ydl_opts(
                tmp_path,
                download_subs=True,
                sub_langs=["ja"],
            ),
            video_id,
            download_subs=True,
            sub_langs=["ja"],
        )

        assert (tmp_path / f"{video_id}.mp4").read_bytes() == expected_bytes
        assert (tmp_path / f"{video_id}.ja.vtt").read_text(encoding="utf-8") == subtitle_text
        assert len(attempt_dirs) == 1
        assert not attempt_dirs[0].exists()

    def test_direct_fallback_proxy_environment_is_serialized(self):
        from vat.downloaders.youtube import _without_http_proxy_env

        entered = threading.Event()
        release = threading.Event()
        errors = []

        def first_worker():
            try:
                with _without_http_proxy_env():
                    entered.set()
                    release.wait(timeout=2)
            except Exception as exc:
                errors.append(exc)

        first = threading.Thread(target=first_worker)
        first.start()
        assert entered.wait(timeout=2)

        acquired = threading.Event()

        def second_worker():
            try:
                with _without_http_proxy_env():
                    acquired.set()
            except Exception as exc:
                errors.append(exc)

        second = threading.Thread(target=second_worker)
        second.start()
        time.sleep(0.05)
        assert not acquired.is_set()
        release.set()
        first.join(timeout=2)
        second.join(timeout=2)
        assert acquired.is_set()
        assert not errors

    def test_clean_partial_downloads_preserves_completed_media_and_subtitles(self, tmp_path):
        (tmp_path / "abc123def45.mp4").write_bytes(b"complete")
        (tmp_path / "abc123def45.ja.vtt").write_text("subtitle", encoding="utf-8")
        (tmp_path / "abc123def45.mp4.part").write_bytes(b"partial")
        (tmp_path / "abc123def45.mp4.part-Frag1").write_bytes(b"fragment")
        (tmp_path / "abc123def45.ytdl").write_text("state", encoding="utf-8")

        YouTubeDownloader._clean_partial_downloads(tmp_path, "abc123def45")

        assert (tmp_path / "abc123def45.mp4").exists()
        assert (tmp_path / "abc123def45.ja.vtt").exists()
        assert not (tmp_path / "abc123def45.mp4.part").exists()
        assert not (tmp_path / "abc123def45.mp4.part-Frag1").exists()
        assert not (tmp_path / "abc123def45.ytdl").exists()

    def test_download_requires_lock_db_path(self, monkeypatch, tmp_path):
        downloader = YouTubeDownloader()

        monkeypatch.setattr(
            downloader,
            "_extract_info_with_retry",
            lambda *_args, **_kwargs: {
                "id": "abc123def45",
                "title": "Test Title",
                "description": "Test Description",
                "duration": 123,
                "uploader": "Uploader",
                "upload_date": "20250101",
                "thumbnail": "https://example.com/thumb.jpg",
                "subtitles": {},
                "automatic_captions": {},
            },
        )
        monkeypatch.setattr(
            downloader,
            "_download_with_retry",
            lambda *_args, **_kwargs: (tmp_path / "abc123def45.mp4").write_bytes(b"00"),
        )

        with pytest.raises(RuntimeError, match="lock_db_path"):
            downloader.download("https://www.youtube.com/watch?v=abc123def45", tmp_path)

    def test_download_acquires_global_resource_lock(self, monkeypatch, tmp_path):
        calls = []

        @contextmanager
        def fake_resource_lock(**kwargs):
            calls.append(kwargs)
            yield object()

        downloader = YouTubeDownloader(
            lock_db_path=str(tmp_path / "locks.db"),
            download_cooldown=17,
            max_concurrent_downloads=2,
        )

        monkeypatch.setattr("vat.downloaders.youtube.resource_lock", fake_resource_lock, raising=False)
        monkeypatch.setattr(
            downloader,
            "_extract_info_with_retry",
            lambda *_args, **_kwargs: {
                "id": "abc123def45",
                "title": "Test Title",
                "description": "Test Description",
                "duration": 123,
                "uploader": "Uploader",
                "upload_date": "20250101",
                "thumbnail": "https://example.com/thumb.jpg",
                "subtitles": {},
                "automatic_captions": {},
            },
        )
        monkeypatch.setattr(
            downloader,
            "_download_with_retry",
            lambda *_args, **_kwargs: (tmp_path / "abc123def45.mp4").write_bytes(b"00"),
        )

        result = downloader.download("https://www.youtube.com/watch?v=abc123def45", tmp_path)

        assert result["video_path"] == tmp_path / "abc123def45.mp4"
        assert calls == [{
            "db_path": str(tmp_path / "locks.db"),
            "resource_type": "youtube_download",
            "cooldown_seconds": 17,
            "timeout_seconds": 21600,
            "lock_ttl_seconds": 5400,
            "max_concurrent": 2,
        }]

    def test_get_ydl_opts_leaves_client_selection_to_yt_dlp(self, tmp_path):
        downloader = YouTubeDownloader()

        opts = downloader._get_ydl_opts(tmp_path)

        assert "extractor_args" not in opts
        assert opts["skip_unavailable_fragments"] is False

    def test_download_with_retry_uses_isolated_cookiefile_copy(self, monkeypatch, tmp_path):
        source_cookiefile = tmp_path / "cookies.txt"
        source_cookiefile.write_text(
            "# Netscape HTTP Cookie File\n"
            ".youtube.com\tTRUE\t/\tFALSE\t0\tSID\ttest-cookie\n",
            encoding="utf-8",
        )

        seen_cookiefiles = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                cookiefile = opts.get("cookiefile")
                seen_cookiefiles.append(cookiefile)
                assert cookiefile is not None
                assert cookiefile != str(source_cookiefile)
                assert Path(cookiefile).read_text(encoding="utf-8") == source_cookiefile.read_text(encoding="utf-8")

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def download(self, urls):
                return 0

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)

        downloader = YouTubeDownloader(cookies_file=str(source_cookiefile))
        opts = downloader._get_ydl_opts(tmp_path)

        downloader._download_with_retry("https://www.youtube.com/watch?v=test12345678", opts, "test12345678")

        assert len(seen_cookiefiles) == 1
        assert not Path(seen_cookiefiles[0]).exists()

    def test_download_with_retry_falls_back_to_android_client(self, monkeypatch, tmp_path):
        calls = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                calls.append(opts)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def download(self, urls):
                if self.opts.get("extractor_args"):
                    raise RuntimeError("ERROR: unable to download video data: HTTP Error 403: Forbidden")
                return 0

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        downloader = YouTubeDownloader()
        opts = downloader._get_ydl_opts(tmp_path)
        downloader._download_with_retry("https://www.youtube.com/watch?v=test12345678", opts, "test12345678")

        assert len(calls) == 1
        assert not calls[0].get("extractor_args")
        assert calls[0]["format"] == downloader.video_format

    def test_download_with_retry_rotates_proxy_candidate_before_fallback(self, monkeypatch, tmp_path):
        calls = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                calls.append(opts)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def download(self, _urls):
                if self.opts.get("proxy") == "http://first:1":
                    raise RuntimeError("ERROR: unable to download video data: HTTP Error 403: Forbidden")
                return 0

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        downloader = YouTubeDownloader(
            proxy="http://first:1",
            proxy_candidates=["http://first:1", "http://second:2"],
        )
        opts = downloader._get_ydl_opts(tmp_path)
        downloader._download_with_retry("https://www.youtube.com/watch?v=test12345678", opts, "test12345678")

        assert [call.get("proxy") for call in calls] == ["http://first:1", "http://second:2"]

    @pytest.mark.parametrize("raises_final_error", [False, True])
    def test_download_with_retry_rotates_candidate_on_masked_403(self, monkeypatch, tmp_path, raises_final_error):
        calls = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                calls.append(opts)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def download(self, _urls):
                if self.opts.get("proxy") == "http://first:1":
                    self.opts["logger"].error("HTTP Error 403: Forbidden")
                    self.opts["logger"].error("fragment 26 not found, unable to continue")
                    self.opts["logger"].error("The downloaded file is empty")
                    if raises_final_error:
                        raise RuntimeError("The downloaded file is empty")
                    return 1
                return 0

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        downloader = YouTubeDownloader(
            proxy="http://first:1",
            proxy_candidates=["http://first:1", "http://second:2"],
        )
        downloader._download_with_retry(
            "https://www.youtube.com/watch?v=test12345678",
            downloader._get_ydl_opts(tmp_path),
            "test12345678",
        )
        assert [call.get("proxy") for call in calls] == ["http://first:1", "http://second:2"]

    def test_download_with_retry_masked_403_uses_no_cookie_without_quality_downgrade(self, monkeypatch, tmp_path):
        cookiefile = tmp_path / "cookies.txt"
        cookiefile.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
        calls = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                calls.append(opts)
                assert opts["format"] == downloader.video_format
                assert opts["skip_unavailable_fragments"] is False

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def download(self, _urls):
                if self.opts.get("cookiefile"):
                    self.opts["logger"].error("HTTP Error 403: Forbidden")
                    self.opts["logger"].error("The downloaded file is empty")
                    return 1
                assert self.opts["logger"].last_error == ""
                return 0

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        downloader = YouTubeDownloader(cookies_file=str(cookiefile))
        downloader._download_with_retry(
            "https://www.youtube.com/watch?v=test12345678",
            downloader._get_ydl_opts(tmp_path),
            "test12345678",
        )
        assert len(calls) == 2
        assert calls[0].get("cookiefile")
        assert "cookiefile" not in calls[1]
        assert "extractor_args" not in calls[1]

    @pytest.mark.parametrize("raises", [False, True])
    def test_refused_cookies_are_dropped_on_the_same_route_and_bot_check_changes_route(
            self, monkeypatch, tmp_path, raises):
        """2026-12-30 实测：cookie 过期后媒体一律 403，不带 cookie 正常；另一条线路则要求登录验证。"""
        cookiefile = tmp_path / "cookies.txt"
        cookiefile.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
        calls = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                calls.append((opts["proxy"], bool(opts.get("cookiefile"))))

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def download(self, _urls):
                if self.opts.get("cookiefile"):
                    error = "ERROR: unable to download video data: HTTP Error 403: Forbidden"
                elif self.opts["proxy"] == "http://first:1":
                    error = "ERROR: [youtube] x: Sign in to confirm you’re not a bot."
                else:
                    return 0
                if raises:
                    raise RuntimeError(error)
                self.opts["logger"].error(error)
                return 1

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        downloader = YouTubeDownloader(proxy="http://first:1", cookies_file=str(cookiefile),
                                       proxy_candidates=["http://first:1", "http://second:2"])
        downloader._download_with_retry(
            "https://www.youtube.com/watch?v=test12345678", downloader._get_ydl_opts(tmp_path), "test12345678")
        assert calls == [("http://first:1", True), ("http://first:1", False),
                         ("http://second:2", True), ("http://second:2", False)]

    @pytest.mark.parametrize("really_gone", [False, True])
    def test_unavailable_with_expired_cookies_is_confirmed_without_them(self, monkeypatch, tmp_path, really_gone):
        """2026-12-30 实测：cookie 过期后，正常视频也会得到 Video unavailable，不能据此标记为不可用。"""
        cookiefile = tmp_path / "cookies.txt"
        cookiefile.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
        used = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.cookies = bool(opts.get("cookiefile"))

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def extract_info(self, _url, download):
                used.append(self.cookies)
                if self.cookies or really_gone:
                    raise RuntimeError("ERROR: [youtube] x: Video unavailable")
                return {"id": "test12345678", "title": "t", "duration": 10}

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        downloader = YouTubeDownloader(proxy="http://first:1", cookies_file=str(cookiefile),
                                       proxy_candidates=["http://first:1", "http://second:2"])
        url = "https://www.youtube.com/watch?v=test12345678"
        assert downloader.get_video_info(url).status == ("unavailable" if really_gone else "ok")
        assert used == [True, False]
        if really_gone:
            with pytest.raises(RuntimeError, match="无法获取视频信息.*Video unavailable"):
                downloader._extract_info_with_retry(url, downloader._get_ydl_opts(tmp_path))
        else:
            assert downloader._extract_info_with_retry(url, downloader._get_ydl_opts(tmp_path))["title"] == "t"
        assert used == [True, False] * 2
        assert not list(Path(tempfile.gettempdir()).glob("vat-yt-cookie-*"))

    def test_valid_cookies_are_used_again_on_the_next_route(self, monkeypatch, tmp_path):
        """第一条线路的出口被拒绝，视频又必须登录才能下载：换线路后要重新带上 cookie。"""
        cookiefile = tmp_path / "cookies.txt"
        cookiefile.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
        calls = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                calls.append((opts["proxy"], bool(opts.get("cookiefile")), bool(opts.get("extractor_args"))))

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def download(self, _urls):
                if self.opts["proxy"] == "http://first:1":
                    raise RuntimeError("HTTP Error 403: Forbidden")
                if not self.opts.get("cookiefile"):
                    raise RuntimeError("Sign in to confirm your age")
                return 0

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        downloader = YouTubeDownloader(proxy="http://first:1", cookies_file=str(cookiefile),
                                       proxy_candidates=["http://first:1", "http://second:2"])
        options = downloader._get_ydl_opts(tmp_path)
        account = bool(options.get("extractor_args"))
        downloader._download_with_retry("https://www.youtube.com/watch?v=test12345678", options, "test12345678")
        assert calls == [("http://first:1", True, account), ("http://first:1", False, False),
                         ("http://second:2", True, account)]

    def test_download_with_retry_empty_file_alone_does_not_rotate(self, monkeypatch, tmp_path):
        calls = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                calls.append(opts)

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def download(self, _urls):
                self.opts["logger"].error("The downloaded file is empty")
                return 1

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        downloader = YouTubeDownloader(
            proxy="http://first:1",
            proxy_candidates=["http://first:1", "http://second:2"],
        )
        with pytest.raises(RuntimeError, match="The downloaded file is empty"):
            downloader._download_with_retry(
                "https://www.youtube.com/watch?v=test12345678",
                downloader._get_ydl_opts(tmp_path),
                "test12345678",
            )
        assert len(calls) == 1

    def test_logger_preserves_causes_and_resets_between_attempts(self):
        adapter = YtDlpLogger()
        adapter.error("HTTP Error 403: Forbidden")
        adapter.error("fragment 26 not found, unable to continue")
        adapter.error("The downloaded file is empty")
        assert "HTTP Error 403: Forbidden" in adapter.last_error
        assert "fragment 26 not found" in adapter.last_error
        assert "The downloaded file is empty" in adapter.last_error
        adapter.reset_last_error()
        adapter.error("The downloaded file is empty")
        assert adapter.last_error == "The downloaded file is empty"

    def test_real_dash_403_then_empty_file_rotates_candidate(self, monkeypatch, tmp_path):
        requests = []
        calls = []
        video_id = "abc123def45"

        class FragmentHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(self.path)
                self.send_error(403)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), FragmentHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"

        class FragmentYoutubeDL(RealYoutubeDL):
            def __init__(self, opts):
                calls.append(opts)
                # Configured route labels select the test outcome; all HTTP
                # traffic stays on the local fixture, not a real proxy.
                super().__init__({**opts, "proxy": ""})

            def download(self, _urls):
                if calls[-1].get("proxy") == "http://second:2":
                    assert self.params["logger"].last_error == ""
                    return 0
                target = str(tmp_path / f"{video_id}.mp4")
                info = {
                    "url": f"{base_url}/missing", "ext": "mp4",
                    "protocol": "http_dash_segments_generator", "is_from_start": True,
                    "fragments": lambda _ctx: iter([{"url": f"{base_url}/missing"}]),
                }
                success, _ = DashSegmentsFD(self, self.params).download(target, info)
                assert not success
                # A second selected track can finish empty after the first
                # track already reported its transport/fragment failure.
                empty_info = {**info, "fragments": lambda _ctx: iter([])}
                success, _ = DashSegmentsFD(self, self.params).download(f"{target}.audio", empty_info)
                assert not success
                return 1

        downloader = YouTubeDownloader(
            proxy="http://first:1",
            proxy_candidates=["http://first:1", "http://second:2"],
        )
        opts = downloader._get_ydl_opts(tmp_path, download_subs=False)
        opts.update({"ignoreerrors": True, "retries": 0, "fragment_retries": 0, "socket_timeout": 1})
        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FragmentYoutubeDL)
        try:
            downloader._download_with_retry(
                f"https://www.youtube.com/watch?v={video_id}", opts, video_id,
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
        assert requests == ["/missing"]
        assert [call.get("proxy") for call in calls] == ["http://first:1", "http://second:2"]
        assert all(call["skip_unavailable_fragments"] is False for call in calls)

    @staticmethod
    def _use_routes(monkeypatch, tmp_path, outcomes):
        """outcomes(线路, 第几次用这条线路) 返回错误信息，或 None 表示成功。返回下载器、线路记录和等待记录。"""
        used, waits = [], []

        class RouteYoutubeDL:
            def __init__(self, opts):
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def download(self, _urls):
                route = self.opts.get("proxy", "直连")
                used.append(route)
                error = outcomes(route, used.count(route))
                if error is None:
                    return 0
                self.opts["logger"].error(error)
                return 1

            def extract_info(self, _url, download=False):
                if self.download([_url]):
                    raise RuntimeError(self.opts["logger"].last_error)
                return {"id": "test12345678"}

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", RouteYoutubeDL)
        monkeypatch.setattr("vat.downloaders.youtube.time.sleep", waits.append)
        return YouTubeDownloader(proxy="a", proxy_candidates=["a", "b", "c"]), used, waits

    _BROKEN = "Unable to download API page: EOF occurred in violation of protocol (_ssl.c:997)"

    @pytest.mark.parametrize("step", ["download", "extract"])
    def test_broken_routes_are_skipped_and_the_first_route_gets_another_turn(self, monkeypatch, tmp_path, step):
        """a 偶尔超时，b、c 已经坏了：不能守着坏线路重试到放弃。"""
        downloader, used, waits = self._use_routes(monkeypatch, tmp_path, lambda route, times: (
            self._BROKEN if route != "a" else "Read timed out." if times == 1 else None))
        opts = downloader._get_ydl_opts(tmp_path)
        if step == "download":
            downloader._download_with_retry("https://www.youtube.com/watch?v=test12345678", opts, "test12345678")
        else:
            assert downloader._extract_info_with_retry("https://www.youtube.com/watch?v=test12345678", opts)
        assert used == ["a", "b", "c", "a"]
        assert waits == [30]

    def test_received_part_is_kept_and_download_goes_on_while_it_grows(self, monkeypatch, tmp_path):
        """网络一直断断续续，但每轮都多下了一点：不清掉已下载的部分，也不因为总等待时间长而放弃。"""
        part = tmp_path / "test12345678.f399.mp4.part"
        part.write_bytes(b"x" * 10)

        def outcome(route, times):
            if route == "a":
                with open(part, "ab") as output:
                    output.write(b"x")
                return None if times == 80 else "Read timed out."
            return self._BROKEN if route == "b" else "HTTP Error 403: Forbidden"

        downloader, used, waits = self._use_routes(monkeypatch, tmp_path, outcome)
        downloader._download_with_retry("https://www.youtube.com/watch?v=test12345678",
                                        downloader._get_ydl_opts(tmp_path), "test12345678")
        assert part.stat().st_size == 90 and used.count("a") == 80
        assert set(waits) == {30}

    def test_download_gives_up_when_nothing_arrives_for_half_an_hour(self, monkeypatch, tmp_path):
        downloader, used, waits = self._use_routes(monkeypatch, tmp_path, lambda *_: self._BROKEN)
        with pytest.raises(RuntimeError, match="分钟未恢复"):
            downloader._download_with_retry("https://www.youtube.com/watch?v=test12345678",
                                            downloader._get_ydl_opts(tmp_path), "test12345678")
        assert 1800 <= sum(waits) < 2400 and used[:6] == ["a", "b", "c"] * 2

    def test_media_requests_are_retried_on_the_same_route_first(self, monkeypatch, tmp_path):
        """通过 Python 调用时 yt-dlp 默认不重试，大文件一次超时就会中断。"""
        downloader = YouTubeDownloader()
        seen = []
        monkeypatch.setattr(downloader, "_attempt_download", lambda url, opts: seen.append(opts))
        downloader._download_with_retry("https://www.youtube.com/watch?v=test12345678",
                                        downloader._get_ydl_opts(tmp_path), "test12345678")
        assert seen[0]["retries"] == seen[0]["fragment_retries"] == 3

    @pytest.mark.parametrize("step", ["download", "extract"])
    def test_refusal_is_answered_with_the_default_client_even_if_other_routes_are_broken(self, monkeypatch, tmp_path, step):
        """a 能连上但被拒绝，b、c 已经坏了：先用 a 不带账号再试，不能按断网等半小时。"""
        part = tmp_path / "test12345678.f399.mp4.part"
        part.write_bytes(b"x")
        downloader, used, waits = self._use_routes(monkeypatch, tmp_path, lambda route, times: (
            self._BROKEN if route != "a" else "HTTP Error 403: Forbidden" if times == 1 else None))
        opts = downloader._get_ydl_opts(tmp_path)
        if step == "download":
            downloader._download_with_retry("https://www.youtube.com/watch?v=test12345678", opts, "test12345678")
        else:
            assert downloader._extract_info_with_retry("https://www.youtube.com/watch?v=test12345678", opts)
        assert used == ["a", "b", "c", "a"] and not waits
        assert part.exists()

    @pytest.mark.parametrize("error", [
        "104857600 bytes read, 953483264 more expected. Giving up after 3 retries",
        "Unable to download API page: Failed to resolve 'www.youtube.com' ([Errno -3] Temporary failure in name resolution)",
        "[0x1] 2 bytes missing (caused by ProxyError)",
        "The read operation timed out",
        "[WinError 10054] 远程主机强迫关闭了一个现有的连接。",
        "HTTP Error 504: Gateway Time-out",
    ])
    def test_every_kind_of_broken_connection_changes_the_route(self, monkeypatch, tmp_path, error):
        downloader, used, waits = self._use_routes(monkeypatch, tmp_path,
                                                   lambda route, times: error if route == "a" else None)
        downloader._download_with_retry("https://www.youtube.com/watch?v=test12345678",
                                        downloader._get_ydl_opts(tmp_path), "test12345678")
        assert used == ["a", "b"] and not waits

    def test_full_disk_is_reported_at_once(self, monkeypatch, tmp_path):
        downloader, used, waits = self._use_routes(
            monkeypatch, tmp_path, lambda *_: "unable to download video data: [Errno 28] No space left on device")
        with pytest.raises(RuntimeError, match="No space left"):
            downloader._download_with_retry("https://www.youtube.com/watch?v=test12345678",
                                            downloader._get_ydl_opts(tmp_path), "test12345678")
        assert used == ["a"] and not waits

    def test_download_with_retry_retries_on_nonzero_return_with_retryable_error(self, monkeypatch, tmp_path):
        attempts = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def download(self, urls):
                attempts.append(list(urls))
                if len(attempts) == 1:
                    self.opts["logger"].error("[download] Got error: EOF occurred in violation of protocol (_ssl.c:997)")
                    return 1
                return 0

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        monkeypatch.setattr("vat.downloaders.youtube.time.sleep", lambda *_args, **_kwargs: None)

        downloader = YouTubeDownloader()
        opts = downloader._get_ydl_opts(tmp_path)

        downloader._download_with_retry("https://www.youtube.com/watch?v=test12345678", opts, "test12345678")

        assert len(attempts) == 2

    def test_extract_info_with_retry_falls_back_to_no_cookie_when_cookie_triggers_reload(self, monkeypatch, tmp_path):
        source_cookiefile = tmp_path / "cookies.txt"
        source_cookiefile.write_text(
            "# Netscape HTTP Cookie File\n"
            ".youtube.com\tTRUE\t/\tFALSE\t0\tSID\ttest-cookie\n",
            encoding="utf-8",
        )

        seen_cookiefiles = []
        warnings = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                seen_cookiefiles.append(opts.get("cookiefile"))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, url, download=False):
                if self.opts.get("cookiefile"):
                    raise RuntimeError("ERROR: [youtube] test12345678: The page needs to be reloaded.")
                return {
                    "id": "test12345678",
                    "title": "Test Title",
                    "description": "Test Description",
                    "duration": 123,
                    "uploader": "Test Uploader",
                    "upload_date": "20250101",
                    "thumbnail": "https://example.com/thumb.jpg",
                    "live_status": "was_live",
                }

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        monkeypatch.setattr("vat.downloaders.youtube.logger.warning", lambda msg: warnings.append(msg))

        downloader = YouTubeDownloader(cookies_file=str(source_cookiefile))
        opts = downloader._get_ydl_opts(tmp_path)
        extract_opts = {k: v for k, v in opts.items() if k != "ignoreerrors"}

        info = downloader._extract_info_with_retry(
            "https://www.youtube.com/watch?v=test12345678",
            extract_opts,
        )

        assert info["id"] == "test12345678"
        assert len(seen_cookiefiles) == 2
        assert seen_cookiefiles[0] is not None
        assert seen_cookiefiles[1] is None
        assert any("youtube.com cookies" in msg for msg in warnings)

    def test_download_with_retry_falls_back_to_no_cookie_when_cookie_triggers_reload(self, monkeypatch, tmp_path):
        source_cookiefile = tmp_path / "cookies.txt"
        source_cookiefile.write_text(
            "# Netscape HTTP Cookie File\n"
            ".youtube.com\tTRUE\t/\tFALSE\t0\tSID\ttest-cookie\n",
            encoding="utf-8",
        )

        seen_cookiefiles = []
        warnings = []

        class FakeYoutubeDL:
            def __init__(self, opts):
                self.opts = opts
                seen_cookiefiles.append(opts.get("cookiefile"))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def download(self, urls):
                if self.opts.get("cookiefile"):
                    raise RuntimeError("ERROR: [youtube] test12345678: The page needs to be reloaded.")
                return 0

        monkeypatch.setattr("vat.downloaders.youtube.YoutubeDL", FakeYoutubeDL)
        monkeypatch.setattr("vat.downloaders.youtube.logger.warning", lambda msg: warnings.append(msg))

        downloader = YouTubeDownloader(cookies_file=str(source_cookiefile))
        opts = downloader._get_ydl_opts(tmp_path)

        downloader._download_with_retry(
            "https://www.youtube.com/watch?v=test12345678",
            opts,
            "test12345678",
        )

        assert len(seen_cookiefiles) == 2
        assert seen_cookiefiles[0] is not None
        assert seen_cookiefiles[1] is None
        assert any("youtube.com cookies" in msg for msg in warnings)
