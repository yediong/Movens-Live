import math

import numpy as np


def camera_packet(index, *, video_offset, duration, source_fps, source_frame_offset=0):

    if (
        type(index) is not int
        or index < 0
        or video_offset < 0
        or duration <= 0.2
        or source_fps <= 0
    ):
        raise ValueError("invalid video packet geometry")
    if type(source_frame_offset) is not int or source_frame_offset < 0:
        raise ValueError("invalid source frame offset")
    deadline = 0.6 + 0.4 * index
    first = 0 if index == 0 else math.floor((0.6 + 0.4 * (index - 1) + 1e-7) * 8) + 1
    last = math.floor((deadline + 1e-7) * 8)
    frames = []
    for tick_index in range(first, last + 1):
        tick = tick_index / 8
        relative = tick - video_offset
        valid = 0 <= relative < duration
        source_index = (
            source_frame_offset + math.floor(min(relative, duration - 0.15) * source_fps + 1e-8)
            if valid
            else None
        )
        frames.append(
            {
                "camera_tick_seconds": tick,
                "valid": valid,
                "source_frame_index": source_index,
                "source_pts_seconds": source_index / source_fps if valid else None,
            }
        )
    return {
        "packet_index": index,
        "available_seconds": deadline,
        "frames": frames,
        "video_offset": video_offset,
        "camera_fps": 8,
        "source_fps": source_fps,
    }


def microphone(source):
    windows = [
        np.asarray(s["audio_waveform"], dtype=np.float32).reshape(-1)
        for s in source["steps"]
        if s["update_semantic_cache"]
    ]
    if not windows or any(w.shape != (9600,) for w in windows):
        raise ValueError("expected complete original 16kHz microphone windows")
    if any(not np.array_equal(a[6400:], b[:3200]) for a, b in zip(windows, windows[1:])):
        raise ValueError("original microphone windows disagree in overlap")
    return np.concatenate([windows[0], *[w[-6400:] for w in windows[1:]]])


def input_text(event):

    return event.get("spoken_text", event["audio"]["text"])


def decode_segment(event, decode):
    wave = decode(event["audio"])
    a = round(event["source_start"] * 16000)
    b = round(event["source_end"] * 16000)
    if a < 0 or b > len(wave) + 1 or b <= a:
        raise ValueError("invalid segment crop")
    return wave[a:b].copy() * event["gain"]


def compose(source, row, decode):
    original = microphone(source)
    observed = len(original)
    limit = round(row.get("session", {}).get("duration_seconds", observed / 16000) * 16000)
    if limit < observed:
        raise ValueError("session ends before original microphone")
    d = row["duplex"]
    speech = []
    decoded = []
    length = observed
    for group in ("inputs", "targets"):
        for event in d[group]:
            wave = decode_segment(event, decode)
            start = round(event["start"] * 16000)
            if start < 0 or start + len(wave) > limit:
                raise ValueError("duplex event outside session timeline")
            length = max(length, start + len(wave))
            decoded.append((group, event, wave, start))

    original = np.pad(original, (0, length - observed))
    inputs = np.zeros_like(original)
    outputs = np.zeros_like(original)
    for group, event, wave, start in decoded:
        dest = inputs if group == "inputs" else outputs
        dest[start : start + len(wave)] += wave
        if group == "targets":
            speech.append([event["start"], event["end"]])

    gain = 1.0
    for mask, headroom in [(inputs > 0, 1 - original), (inputs < 0, -1 - original)]:
        if mask.any():
            gain = min(gain, float(np.min(headroom[mask] / inputs[mask])))
    if gain <= 0:
        raise ValueError("no headroom for duplex input")
    mixed = original + inputs * gain
    result = dict(source)
    result["steps"] = []
    for step in source["steps"]:
        new = dict(step)
        if step["update_semantic_cache"]:
            start = step["semantic_window_index"] * 6400
            new["audio_waveform"] = mixed[start : start + 9600].copy()
        result["steps"].append(new)
    lo = round(row["timing"]["t_q_start"] * 16000)
    hi = min(len(original), round(row["timing"]["t_a_end"] * 16000))
    mask = np.zeros(len(original), dtype=bool)
    mask[lo:hi] = True
    result["visual_duplex_target"] = {
        "waveform": outputs,
        "sample_rate": 16000,
        "loss_mask": mask,
        "speech_intervals": speech,
        "silence_is_supervised_inside_mask": True,
        "controls": d["controls"],
        "task": row["visual_task"],
        "input_overlay_gain": gain,
        "text_target_policy": d["target_text_supervision"],
    }
    result["visual_duplex_input"] = {
        "waveform": mixed,
        "sample_rate": 16000,
        "clock": "session_seconds",
        "original_microphone_samples": observed,
        "original_microphone_padding_samples": length - observed,
        "padded_original_tail_is_observed": False,
    }
    result["hfd_streaming_vqa"] = {
        "id": row["id"],
        "video": row["video"],
        "timing": row["timing"],
        "qa": row["qa"],
        "visual_task": row["visual_task"],
        "training_integration_verified": False,
    }
    if "hesitation_evaluation" in d:
        result["hfd_streaming_vqa"]["hesitation_evaluation"] = d["hesitation_evaluation"]
        result["hfd_streaming_vqa"]["input_utterances"] = [
            {
                "start": e["start"],
                "end": e["end"],
                "text": input_text(e),
                "kind": e["kind"],
                "utterance_complete": e.get("utterance_complete", True),
            }
            for e in d["inputs"]
        ]
    return result


def text_at(row, time):
    for e in row["duplex"]["targets"]:
        if (
            e["start"] <= time < e["end"]
            and e["source_start"] == 0
            and abs(e["source_end"] - e["audio"]["duration_seconds"]) < 1e-6
        ):
            return e["audio"]["text"]
    return ""
