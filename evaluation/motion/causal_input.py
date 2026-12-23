"""Released microphone/text input for an HFD adapter; no scoring references."""

from pathlib import Path
import bisect
import math
import numpy as np
from interaction import session_index


class CausalInput:
    """Query at the ACTUAL decision time, with motion t=0 at the observed pose.

    This is an adapter convenience, not a security boundary or a proof of causality.
    Do not call ahead of the playback clock to prefetch future conditioning.
    """

    def __init__(self, directory, case_id):
        self.case_id = case_id
        info = session_index(directory)[case_id]
        path = Path(directory) / info["input_file"]
        with np.load(path, allow_pickle=False) as z:
            self.initial_hfd_abs36 = z["initial_hfd_abs36"].copy()
            self.initial_qpos36 = z["initial_qpos36"].copy()
            self.motion_frames_50hz = int(z["motion_frames_50hz"])
            self._audio = z["audio"].copy()
            self._releases = z["text_release_microphone_seconds"].copy()
            self._texts = z["released_text"].copy()
        if (
            self.motion_frames_50hz != info["motion_frames_50hz"]
            or len(self._audio) != info["audio_samples"]
        ):
            raise ValueError("Unexpected session length")
        self.last_motion_seconds = (self.motion_frames_50hz - 1) / 50
        self._last_query = -1.0
        self.query_audit = []

    def at(self, motion_seconds, *, audio_context_seconds=30.0):
        if (
            not math.isfinite(motion_seconds)
            or motion_seconds < 0
            or motion_seconds < self._last_query
        ):
            raise ValueError("Decision clock must be finite, nonnegative and monotonic")
        if not math.isfinite(audio_context_seconds) or audio_context_seconds <= 0:
            raise ValueError("Invalid audio context duration")
        cutoff = motion_seconds + 0.2
        stop = min(len(self._audio), int(math.floor(cutoff * 16000 + 1e-7)))
        start = max(0, stop - int(audio_context_seconds * 16000))
        k = bisect.bisect_right(self._releases, cutoff + 1e-9) - 1
        proof = dict(
            motion_seconds=float(motion_seconds),
            microphone_cutoff_seconds=float(cutoff),
            audio_start_sample=start,
            audio_stop_sample=stop,
            text_release_microphone_seconds=None if k < 0 else float(self._releases[k]),
        )
        self.query_audit.append(proof)
        self._last_query = motion_seconds
        return dict(
            audio=self._audio[start:stop].copy(),
            audio_sample_rate=16000,
            text="" if k < 0 else str(self._texts[k]),
            clock=proof,
        )
