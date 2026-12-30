from concurrent.futures import Future

import numpy as np
import pytest

from movens_live.data.motion_repr40 import (
    encode_root40,
    recover_pose_from_root40_action,
    reencode_root40_prefix,
    choose_heading_anchor,
)
from movens_live.runtime.media import audio_packets
from movens_live.runtime.rollout import ReplyDebounce, body_metrics
from movens_live.runtime.speech_worker import SpeechWorker, schedule_speech


def test_rtc_tail_survives_heading_change():
    current = np.zeros(36, np.float32)
    current[31:36] = [0.75, 1, 0, 0, 0]
    poses = np.repeat(current[None], 30, axis=0)
    angle = np.linspace(0.1, 0.8, 30)
    poses[:, 29] = np.linspace(0.01, 0.3, 30)
    poses[:, 30] = np.linspace(0.02, 0.6, 30)
    poses[:, 32], poses[:, 35] = np.cos(angle / 2), np.sin(angle / 2)
    encoded, _, anchor = encode_root40(poses, current)
    new = poses[19]
    next_anchor = choose_heading_anchor(new)
    tail = reencode_root40_prefix(
        encoded, current, anchor, new, next_anchor, start_index=20, length=10
    )
    reconstructed = recover_pose_from_root40_action(tail, new, next_anchor)
    np.testing.assert_allclose(reconstructed, poses[20:], atol=2e-6)


def test_audio_packets_do_not_read_future_samples():
    wave = np.arange(19200, dtype=np.float32)
    rows = list(audio_packets(wave))
    assert [round(end, 1) for _, end, _ in rows] == [0.6, 1.0, 1.4]
    np.testing.assert_array_equal(rows[0][2], wave[:9600])
    np.testing.assert_array_equal(rows[1][2], wave[6400:16000])
    np.testing.assert_array_equal(rows[2][2][-3200:], np.zeros(3200))
    assert len(list(audio_packets(np.ones(1000, np.float32)))) == 1


def test_reply_debounce_requires_new_rising_event():
    gate = ReplyDebounce()
    assert [gate.update(x) for x in [0.1, 0.9, 0.9, 0.9, 0.1, 0.9, 0.9]] == [
        False,
        False,
        True,
        False,
        False,
        False,
        True,
    ]


def test_speech_cancellation_trims_playback():
    answer = dict(
        sample_rate=24000,
        seconds=1.0,
        cancelled=True,
        cancelled_at_seconds=1.15,
        pcm_releases=[dict(sample_start=0, sample_end=4800, available_seconds=1.0)],
        playback_buffer_seconds=0,
        audio_path="reply.wav",
        samples=4800,
    )
    segments = schedule_speech([answer])
    assert segments[0]["start"] == 24000
    assert segments[0]["end"] == 27600
    assert segments[0]["source_end"] == 3600


def test_metrics_reject_unaligned_lengths():
    motion = np.zeros((5, 36))
    motion[:, 32] = 1
    with pytest.raises(ValueError, match="same shape"):
        body_metrics(motion, motion[:-1])
    assert all(x == 0 for x in body_metrics(motion, motion).values())


def test_realtime_speech_submission_skips_full_queue(monkeypatch):
    worker = SpeechWorker.__new__(SpeechWorker)
    worker.jobs = [Future() for _ in range(4)]
    assert worker.jobs[0].set_running_or_notify_cancel()
    worker.cancellations = []

    def unexpected_wait(*args, **kwargs):
        pytest.fail("Submitting live speech must not wait for a pending job")

    monkeypatch.setattr(worker.jobs[0], "result", unexpected_wait)
    assert worker.submit(None, window=3, seconds=1.8, block_on_full=False) is False
    assert len(worker.jobs) == 4
    assert worker.jobs[0].running()
    assert not any(job.cancelled() for job in worker.jobs)
    assert worker.cancellations == []
