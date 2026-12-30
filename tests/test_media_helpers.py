"""media helpers 契约测试。"""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from vat.media.audio import extract_audio_ffmpeg
from vat.media.probe import probe_media_info


class TestProbeMediaInfo:
    def test_probe_media_info_parses_ffprobe_json(self, monkeypatch, tmp_path):
        video = tmp_path / "video.mp4"
        video.write_bytes(b"00")
        payload = {
            "format": {"duration": "10.5", "size": "12345", "bit_rate": "999"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080, "r_frame_rate": "30000/1001"},
                {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2},
            ],
        }
        monkeypatch.setattr(
            "subprocess.run",
            lambda *args, **kwargs: SimpleNamespace(stdout=json.dumps(payload)),
        )

        info = probe_media_info(video)

        assert info["duration"] == 10.5
        assert info["video"]["fps"] > 29
        assert info["audio"]["codec"] == "aac"

    def test_probe_media_info_returns_none_when_ffprobe_missing(self, monkeypatch, tmp_path):
        video = tmp_path / "video.mp4"
        video.write_bytes(b"00")
        monkeypatch.setattr(
            "subprocess.run",
            lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError("ffprobe missing")),
        )

        assert probe_media_info(video) is None


class TestExtractAudioFfmpeg:
    def test_extract_audio_ffmpeg_raises_when_input_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            extract_audio_ffmpeg(tmp_path / "missing.mp4", tmp_path / "audio.wav")

    def test_extract_audio_ffmpeg_invokes_ffmpeg(self, monkeypatch, tmp_path):
        video = tmp_path / "video.mp4"
        audio = tmp_path / "audio.wav"
        video.write_bytes(b"00")
        calls = []

        def fake_run(cmd, **_):
            calls.append(cmd)
            if cmd[0] == "ffmpeg":
                Path(cmd[-1]).write_bytes(b"11")
            return SimpleNamespace(returncode=0, stdout="{}")

        monkeypatch.setattr("subprocess.run", fake_run)

        extract_audio_ffmpeg(video, audio)

        assert calls
        assert audio.exists()

    def test_extract_audio_ffmpeg_raises_runtime_error_on_failure(self, monkeypatch, tmp_path):
        video = tmp_path / "video.mp4"
        audio = tmp_path / "audio.wav"
        video.write_bytes(b"00")

        def fake_run(cmd, **_):
            if cmd[0] == "ffprobe":
                return SimpleNamespace(returncode=0, stdout="{}")
            raise subprocess.CalledProcessError(returncode=1, cmd=cmd, stderr="failed")

        monkeypatch.setattr("subprocess.run", fake_run)

        with pytest.raises(RuntimeError, match="音频提取失败"):
            extract_audio_ffmpeg(video, audio)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="需要 ffmpeg")
class TestInterruptedExtraction:
    """提取到一半停下，继续时不能把半截音频当成完整的。"""

    @pytest.fixture(params=["mp4", "mkv"])
    def video(self, tmp_path, request):
        path = tmp_path / f"video.{request.param}"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:d=30:r=5", "-f", "lavfi",
                        "-i", "sine=300:d=30", "-c:a", "aac", "-pix_fmt", "yuv420p", str(path)], check=True)
        return path

    def test_failure_leaves_nothing_behind(self, video, tmp_path, monkeypatch):
        real = subprocess.run

        def stopped(cmd, **options):
            if cmd[0] == "ffmpeg":
                Path(cmd[-1]).write_bytes(b"RIFF" + bytes(100_000))
                raise KeyboardInterrupt
            return real(cmd, **options)

        monkeypatch.setattr("subprocess.run", stopped)
        audio = tmp_path / "out" / "audio.wav"
        with pytest.raises(KeyboardInterrupt):
            extract_audio_ffmpeg(video, audio)
        assert list(audio.parent.iterdir()) == []

    def test_video_with_a_wrong_duration_is_still_usable(self, video, tmp_path, monkeypatch):
        """ffmpeg 正常结束却比标称的短：可能是视频自己标错了时长，照常使用，但下次不直接复用。"""
        real = subprocess.run
        monkeypatch.setattr("subprocess.run", lambda cmd, **options: real(
            [*cmd[:-1], "-t", "10", cmd[-1]] if cmd[0] == "ffmpeg" else cmd, **options))
        audio = tmp_path / "audio.wav"
        extract_audio_ffmpeg(video, audio, reuse=True)
        assert audio.stat().st_size == pytest.approx(10 * 32000, rel=0.02)
        monkeypatch.undo()
        extract_audio_ffmpeg(video, audio, reuse=True)
        assert audio.stat().st_size == pytest.approx(30 * 32000, rel=0.02)

    def test_only_a_complete_file_is_reused(self, video, tmp_path):
        audio = tmp_path / "audio.wav"
        extract_audio_ffmpeg(video, audio, reuse=True)
        complete = audio.read_bytes()
        audio.write_bytes(complete[:len(complete) // 2])  # 旧版本被强行结束时留下的
        extract_audio_ffmpeg(video, audio, reuse=True)
        assert audio.read_bytes() == complete
        made = audio.stat().st_mtime_ns
        extract_audio_ffmpeg(video, audio, reuse=True)
        assert audio.stat().st_mtime_ns == made
