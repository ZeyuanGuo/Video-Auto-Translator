from vat.downloaders.progress import DownloadProgressLogger


def test_live_progress_is_throttled_per_stream_and_has_no_false_percent(monkeypatch, caplog):
    clock = [0]
    monkeypatch.setattr("vat.downloaders.progress.time.monotonic", lambda: clock[0])
    reporter = DownloadProgressLogger("video", "http://user:password@host:11462?token=secret", live=True)
    packet = {"status": "downloading", "info_dict": {"format_id": "299"},
              "downloaded_bytes": 1048576, "fragment_index": 12, "fragment_count": 20,
              "speed": 2097152, "filename": "/output/video.f299.mp4.part"}
    reporter(packet)
    reporter(packet)
    clock[0] = 31
    reporter(packet)
    reporter({**packet, "status": "finished"})
    messages = [record.message for record in caplog.records if "[LIVE_DOWNLOAD]" in record.message]
    assert len(messages) == 3
    assert "实时录制" in messages[0]
    assert "1.0 MiB" in messages[0] and "12/20" in messages[0]
    assert "2.00 MiB/s" in messages[0]
    assert "流接收完成，待校验" in messages[-1]
    assert "password" not in caplog.text and "secret" not in caplog.text
    assert "%" not in caplog.text


def test_audio_progress_is_not_suppressed_by_video_progress(monkeypatch, caplog):
    monkeypatch.setattr("vat.downloaders.progress.time.monotonic", lambda: 0)
    reporter = DownloadProgressLogger("video", "DIRECT", live=True)
    for stream in ("299", "140"):
        reporter({"status": "downloading", "info_dict": {"format_id": stream}, "downloaded_bytes": 1})
    assert len([record for record in caplog.records if "[LIVE_DOWNLOAD]" in record.message]) == 2
