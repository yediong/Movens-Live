from __future__ import annotations

import hashlib
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

PROFILES = {
    "single_short",
    "multi_single",
    "multi_babble",
    "mixed_short",
    "continuous",
    "same_voice_aside",
}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def contained(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Third-party path escapes production root: {relative}")
    return path


@lru_cache(maxsize=1024)
def verify_primitive(directory, expected_hash, stamps):

    digest = hashlib.sha256()
    for filename in ("joint_pos.csv", "body_pos.csv", "body_quat.csv"):
        digest.update(filename.encode() + b"\0")
        digest.update(file_hash(Path(directory) / filename).encode() + b"\0")
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"Third-party primitive motion changed: {directory}")


def replace_microphone(item, recipe, root):

    sid = recipe["session_id"]
    audio = recipe["audio"]
    if tuple(
        audio[k]
        for k in (
            "sample_rate",
            "channels",
            "sample_width_bytes",
            "window_samples",
            "stride_samples",
        )
    ) != (16000, 1, 2, 9600, 6400):
        raise ValueError("Invalid third-party waveform geometry")
    timeline = contained(root, recipe["timeline"]["path"])
    if file_hash(timeline) != recipe["timeline"]["file_sha256"]:
        raise ValueError(f"Third-party timeline corrupted: {sid}")
    steps = item["steps"]
    with np.load(timeline, allow_pickle=False) as stored:
        for key in stored.files:
            if key == "states":
                continue
            actual = np.asarray([s[key] for s in steps], dtype=stored[key].dtype)
            if actual.shape != stored[key].shape or not np.array_equal(actual, stored[key]):
                raise ValueError(f"Third-party timing/supervision drift: {sid}/{key}")
    if len(steps) != recipe["timeline"]["action_steps"]:
        raise ValueError(f"Third-party action timeline length drift: {sid}")
    for expected in recipe["supervision_targets"]:
        step = steps[expected["step_index"]]
        for key, value in expected.items():
            if isinstance(value, float):
                equal = np.isclose(step[key], value, rtol=0, atol=1e-6)
            else:
                equal = step[key] == value
            if not equal:
                raise ValueError(f"Third-party sparse target drift: {sid}/{key}")
    actual_speech = item["microphone_speech_intervals"]
    if len(actual_speech) != len(recipe["target_speech_events"]):
        raise ValueError("Third-party target speech event count changed")
    for actual, expected in zip(actual_speech, recipe["target_speech_events"]):
        if any(
            abs(round(actual[k] * 16000) - expected[e]) > 1
            for k, e in (("start_seconds", "start_sample"), ("end_seconds", "end_sample"))
        ):
            raise ValueError(f"Third-party target speech shifted: {sid}")
    path = contained(root, audio["path"])
    if file_hash(path) != audio["sha256"]:
        raise ValueError(f"Third-party audio corrupted: {sid}")
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Third-party WAV header mismatch")
        waveform = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768.0
    count = int(audio["window_count"])
    if len(waveform) != audio["sample_count"] or len(waveform) != (count - 1) * 6400 + 9600:
        raise ValueError("Third-party WAV length mismatch")
    semantic = [s for s in steps if s["update_semantic_cache"]]
    if [s["semantic_window_index"] for s in semantic] != list(range(count)):
        raise ValueError("Third-party semantic windows are not consecutive")
    for step in steps:
        step["source_id"] = f"third-party::{sid}"
        step["source_audio_key"] = sid
        if step["update_semantic_cache"]:
            start = int(step["semantic_window_index"]) * 6400
            step["audio_waveform"] = waveform[start : start + 9600].copy()
            step["audio_sampling_rate"] = 16000
            step.pop("vlm_hidden_states", None)
    item.update(
        source_id=f"third-party::{sid}",
        source_audio_key=sid,
        interaction_task="third-party",
        third_party_profile=recipe["session_type"],
        third_party_background_language=recipe["background_language"],
        third_party_interference_intervals=recipe["interference_intervals"],
        frozen_audio_path=str(path),
    )

    return item
