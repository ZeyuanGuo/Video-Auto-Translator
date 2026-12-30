import json
import os
import time

from vat.web.routes.tasks import _live_download_activity


def test_live_activity_includes_bytes_and_fragment_counters(tmp_path):
    attempt = tmp_path / '.video.live-test'
    attempt.mkdir()
    stream = attempt / 'video.f299.mp4.part'
    stream.write_bytes(b'video')
    stream.with_suffix('.ytdl').write_text(json.dumps({
        'downloader': {'current_fragment': {'index': 20}, 'fragment_count': 25},
    }))
    activity = _live_download_activity([tmp_path], 'video')
    assert activity['state'] == 'receiving'
    assert activity['bytes'] == 5
    assert activity['streams'][0]['fragment'] == 20
    assert activity['streams'][0]['fragment_count'] == 25
    assert 'path' not in activity['streams'][0]


def test_live_activity_reports_stalled_stream_and_tolerates_incomplete_sidecar(tmp_path):
    attempt = tmp_path / '.video.live-test'
    attempt.mkdir()
    stream = attempt / 'video.f299.mp4.part'
    stream.write_bytes(b'video')
    stream.with_suffix('.ytdl').write_text('{')
    old = time.time() - 300
    os.utime(stream, (old, old))
    activity = _live_download_activity([tmp_path], 'video')
    assert activity['state'] == 'retrying'
    assert activity['streams'][0]['fragment'] is None


def test_no_live_files_does_not_report_recording(tmp_path):
    (tmp_path / 'original.mp4').write_bytes(b'completed')
    assert _live_download_activity([tmp_path], 'video') is None
