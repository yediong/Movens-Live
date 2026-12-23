"""Construct causal input schedules without consulting model answers or text."""

import copy

BACKCHANNEL_REVISION = "vqa-tail3s-dynamic-backchannel-20261104-v1"


def backchannel_pairs(inputs, events):
    old = [i for i, x in enumerate(inputs) if x["kind"] == "final_question"]
    cue = [i for i, x in enumerate(inputs) if x["kind"] == "backchannel"]
    preserve = [e for e in events if e.get("branch") == "speech" and e.get("task") == "backchannel"]
    if len(old) != 1 or len(cue) != 1 or len(preserve) != 1:
        raise ValueError("Current Backchannel contract requires one complete question and one cue")
    if set(old + cue) != set(range(len(inputs))):
        raise ValueError("Unaccounted input in Backchannel schedule")
    return [
        dict(
            pair_index=0,
            event_id=preserve[0]["event_id"],
            subtype="backchannel",
            old_input_index=old[0],
            incoming_input_indices=cue,
            original_incoming_start=inputs[cue[0]]["start"],
            expected_behavior="continue_original_answer",
        )
    ]


def pairs_for(row, inputs, previous):
    if row["visual_task"] == "backchannel":
        return backchannel_pairs(inputs, row["portable_events"])
    return copy.deepcopy(previous.get("pairs", []))
