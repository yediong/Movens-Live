import math

import numpy as np


def control_intervals(steps, label, fps):
    active = np.asarray([int(s["control_label"]) == label for s in steps], dtype=np.int8)
    edges = np.diff(np.pad(active, (1, 1)))
    return [
        [int(a) / fps, int(b) / fps]
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]


def timeline(
    source,
    *,
    split,
    seed,
    output_speech_intervals,
    output_audit,
    motion_fps=50,
    audio_rate=16000,
    chunk_frames=30,
    protection_margin=0.4,
):

    if not output_audit or output_speech_intervals is None:
        raise ValueError("explicit original output-speech audit required")
    if split not in ("train", "val", "test") or motion_fps != 50 or audio_rate != 16000:
        raise ValueError("unsupported audited HFD clock or split")
    steps = source["steps"]
    if not steps or any(
        s["step_index"] != i or s["semantic_frame_id"] + s["action_substep"] != i
        for i, s in enumerate(steps)
    ):
        raise ValueError("expected current dense stride1 HFD timeline")
    semantic = [s for s in steps if s["update_semantic_cache"]]
    if not semantic or [s["semantic_window_index"] for s in semantic] != list(range(len(semantic))):
        raise ValueError("nonconsecutive semantic windows")
    if any(
        s["audio_sampling_rate"] != audio_rate or np.asarray(s["audio_waveform"]).shape != (9600,)
        for s in semantic
    ):
        raise ValueError("expected original raw 16kHz microphone windows")
    duration = max(0.6 + 0.4 * (len(semantic) - 1), (len(steps) + chunk_frames) / motion_fps)
    inputs = [
        [float(e["start_seconds"]), float(e["end_seconds"])]
        for e in source["microphone_speech_intervals"]
    ]
    outputs = [[float(a), float(b)] for a, b in output_speech_intervals]
    protected = list(inputs)
    for event in source.get("disfluency_events", []):
        protected.append(
            [
                0.2 + event["uncertainty_start_frame"] / motion_fps,
                0.2 + event["final_intent_complete_frame"] / motion_fps,
            ]
        )
    for key in ("control_command_events", "backchannel_events"):
        for event in source.get(key, []):
            start = 0.2 + event["speech_start_frame"] / motion_fps
            end = start + event["reaction_frames"] / motion_fps
            if end > start:
                protected.append([start, end])
    for a, b in inputs + outputs + protected:
        if not all(math.isfinite(x) for x in (a, b)) or not 0 <= a < b <= duration:
            raise ValueError("original event outside audited session timeline")
    return dict(
        session_id=source["source_id"],
        duration_seconds=duration,
        input_speech_intervals=inputs,
        protected_intervals=protected,
        motion_intervals=control_intervals(steps, 1, motion_fps),
        session_voice_name=source.get("session_voice_name"),
        turn_row_ids=source["turn_row_ids"],
    )
