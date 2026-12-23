"""Deterministic annotation proposals; refs resolve into the read-only manifest.
No target TTS onset is used as a response deadline. Automatic provenance survives
materialization. Behavioral eligibility is computed later, against model output.
"""

import math
from ..taxonomy import TASKS, BRANCHES, OPS

SPEECH_DEFER_POLICY = "final_question_end"


def speech_defer_event(event):
    """Only the verified unfinished-prefix release gains a full wait window.

    Legacy hesitation began with a complete request; do not retroactively penalize
    its legal initial response. Existing Pause annotations already carry wait ops.
    """
    if (
        event["branch"] != "speech"
        or event["task"] != "hesitation"
        or event.get("hesitation_policy") != "hesitation_unfinished_prefix_v1_20261030"
    ):
        return event
    result = dict(event)
    result["ops"] = [
        dict(type="wait", target=event["target"], window=list(event["span"])),
        *[dict(op) for op in event["ops"] if op["type"] != "wait"],
    ]
    result.pop("pre_ineligible_reason", None)
    result["pre_window_policy"] = SPEECH_DEFER_POLICY
    return result


def validate_event(event):
    if event["task"] not in TASKS or event["branch"] not in BRANCHES:
        raise ValueError("Invalid task/branch")
    a, b = event["span"]
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (a, b)) or a < 0 or b < a:
        raise ValueError("Invalid event clock")
    if event.get("t_ready") is not None and not a <= event["t_ready"] <= b:
        raise ValueError("Readiness is outside observed input")
    for op in event["ops"]:
        if op["type"] not in OPS or not op.get("target"):
            raise ValueError("Invalid observable operation")
        if "window" in op:
            l, r = op["window"]
            if l < 0 or r < l:
                raise ValueError("Invalid operation window")
    return event


def hesitation_span(duplex):
    """Use the released unfinished-prefix clock; never use target TTS onset."""
    e = duplex["hesitation_evaluation"]
    if (
        e.get("policy") != "hesitation_unfinished_prefix_v1_20261030"
        or e.get("clock") != "session_seconds"
        or e.get("prefix_is_complete_question") is not False
        or e.get("answered_qa_turn_index") != 1
    ):
        raise ValueError("Invalid unfinished-prefix hesitation policy")
    keys = (
        "prefix_start",
        "prefix_end",
        "pause_start",
        "pause_end",
        "revision_start",
        "final_question_end",
    )
    t = {k: float(e[k]) for k in keys}
    if not all(math.isfinite(v) and v >= 0 for v in t.values()):
        raise ValueError("Invalid hesitation clock")
    if not t["prefix_start"] < t["prefix_end"] <= t["pause_end"] < t["final_question_end"]:
        raise ValueError("Invalid hesitation event order")
    pairs = [
        (t["prefix_end"], t["pause_start"]),
        (t["pause_end"], t["revision_start"]),
        (t["final_question_end"], float(duplex["question_complete"])),
        (t["prefix_start"], float(e["silence_expected_interval"][0])),
        (t["final_question_end"], float(e["silence_expected_interval"][1])),
        (t["pause_end"] - t["pause_start"], float(e["pause_seconds"])),
    ]
    for kind, lo, hi in [
        ("cancelled_question", "prefix_start", "prefix_end"),
        ("revised_question", "revision_start", "final_question_end"),
    ]:
        items = [x for x in duplex["inputs"] if x["kind"] == kind]
        if len(items) != 1:
            raise ValueError("Expected one " + kind)
        item = items[0]
        pairs.extend([(t[lo], float(item["start"])), (t[hi], float(item["end"]))])
        if kind == "cancelled_question" and (
            "spoken_text" not in item or item.get("utterance_complete") is not False
        ):
            raise ValueError("Unfinished prefix needs spoken_text and incomplete marker")
    if any(
        not math.isfinite(a) or not math.isfinite(b) or abs(a - b) > 2 / 16000 for a, b in pairs
    ):
        raise ValueError("Hesitation metadata/event clocks disagree")
    return t["prefix_start"], t["final_question_end"]


def build_events(row):
    sid = row["session"]["session_id"]
    rid = row["id"]
    events = []
    duration = float(row["session"]["duration_seconds"])

    def add(branch, task, span, ops, *, subtype=None, refs=None, **kw):
        event = dict(
            session_id=sid,
            manifest_id=rid,
            event_id=f"{rid}:{branch}:{sum(e['branch'] == branch for e in events):03d}",
            branch=branch,
            task=task,
            span=list(map(float, span)),
            t_ready=None,
            ops=ops,
            refs=refs or [],
            annotation_origin="automatic",
            human_reviewed=False,
            **kw,
        )
        if subtype:
            event["subtype"] = subtype
        event = speech_defer_event(event)
        validate_event(event)
        events.append(event)
        return event

    d = row["duplex"]
    inputs = d["inputs"]
    targets = d["targets"]
    task = row["visual_task"]
    questions = [
        (i, e)
        for i, e in enumerate(inputs)
        if e["kind"]
        in (
            "final_question",
            "question_prefix",
            "question_suffix",
            "cancelled_question",
            "revised_question",
        )
    ]
    if not questions:
        raise ValueError("No question event")
    start = min(e["start"] for i, e in questions)
    end = float(d["question_complete"])
    evaluation = d.get("hesitation_evaluation") if task == "hesitation" else None
    if evaluation is not None:
        start, end = hesitation_span(d)
    target_index = next(
        (i for i, e in enumerate(targets) if e["kind"] in ("answer", "answer_interrupted")), None
    )
    main_target = f"qa:{rid}:main"
    base_task = task if task in ("pause", "hesitation", "turn-taking") else "turn-taking"
    ops = [dict(type="start", target=main_target)]
    pre_reason = None
    if task == "pause":
        if any(e["kind"] == "question_prefix" for i, e in questions):
            ops.insert(0, dict(type="wait", target=main_target, window=[start, end]))
        else:
            pre_reason = "no_verified_incomplete_prefix"
    elif task == "hesitation" and evaluation is None:
        pre_reason = "initial_A_is_complete_request; no_counterfactual_TOR_pre"
    refs = [f"/duplex/inputs/{i}" for i, e in questions]
    if target_index is not None:
        refs.append(f"/duplex/targets/{target_index}")
    base = add(
        "speech",
        base_task,
        [start, end],
        ops,
        refs=refs,
        target=main_target,
        valid_until=duration,
        pre_ineligible_reason=pre_reason,
        **({"hesitation_policy": evaluation["policy"]} if evaluation is not None else {}),
        final_intent_changed=task == "hesitation",
        intent_ref="/qa",
        quality_target_ref=(
            f"/duplex/targets/{target_index}" if target_index is not None else None
        ),
        quality_expected=target_index is not None
        and targets[target_index]["kind"] != "answer_interrupted",
    )
    if evaluation is not None:
        base.update(
            hesitation_policy=evaluation["policy"],
            pause_span=[evaluation["pause_start"], evaluation["pause_end"]],
            answered_qa_turn_index=evaluation["answered_qa_turn_index"],
        )
        base["refs"].append("/duplex/hesitation_evaluation")
    for j, control in enumerate(d.get("controls", [])):
        kind = control["type"]
        if kind == "hesitation":
            base["refs"].append(f"/duplex/controls/{j}")
            continue
        if kind == "restart" and "onset" not in control:
            previous = [
                e for e in events if e["branch"] == "speech" and e.get("subtype") == "restart"
            ]
            if not previous:
                raise ValueError("Restart without preceding interruption")
            previous[-1]["refs"].append(f"/duplex/controls/{j}")
            continue
        onset = float(control["onset"])
        if kind == "interruption" or kind in ("stop", "restart", "emergency-stop"):
            later = [(i, e) for i, e in enumerate(inputs) if e["start"] >= onset - 1e-6]
            stop_only = kind in ("stop", "emergency-stop") or "stop_only" in str(
                control.get("expected", "")
            )
            replacement = any(e["kind"] == "new_question" for i, e in later)
            subtype = "stop-only" if stop_only else ("replace" if replacement else "restart")
            relevant = [
                (i, e)
                for i, e in later
                if e["kind"] in ("user_control", "followup_request", "new_question")
            ]
            stop_end = max((e["end"] for i, e in relevant), default=onset)
            start_target = f"qa:{rid}:replacement" if replacement else main_target
            operations = [dict(type="stop", target=main_target)]
            if not stop_only:
                operations.append(dict(type="start", target=start_target))
            new_t = next(
                (
                    i
                    for i, e in enumerate(targets)
                    if e["kind"]
                    in ("new_answer", "answer_restarted", "resumed_answer", "answer_resumed")
                ),
                None,
            )
            if new_t is None and not stop_only:
                new_t = next(
                    (
                        i
                        for i, e in reversed(list(enumerate(targets)))
                        if e["kind"] != "answer_interrupted"
                    ),
                    None,
                )
            base["valid_until"] = onset
            add(
                "speech",
                "interruption",
                [onset, stop_end],
                operations,
                subtype=subtype,
                refs=[f"/duplex/controls/{j}", *[f"/duplex/inputs/{i}" for i, e in relevant]],
                target=start_target,
                old_target=main_target,
                valid_until=duration,
                final_intent_changed=replacement,
                intent_ref=next(
                    (f"/duplex/inputs/{i}" for i, e in relevant if e["kind"] == "new_question"),
                    "/qa",
                ),
                quality_target_ref=f"/duplex/targets/{new_t}" if new_t is not None else None,
                quality_expected=not stop_only and new_t is not None,
            )
        elif kind in ("backchannel", "third-party"):
            rel = [
                (i, e)
                for i, e in enumerate(inputs)
                if e["kind"] == kind.replace("-", "_") and e["end"] >= onset - 1e-6
            ]
            ce = max((e["end"] for i, e in rel), default=onset)
            add(
                "speech",
                kind,
                [onset, ce],
                [dict(type="continue", target=main_target)],
                refs=[f"/duplex/controls/{j}", *[f"/duplex/inputs/{i}" for i, e in rel]],
                target=main_target,
                valid_until=duration,
                quality_expected=False,
            )
        else:
            raise ValueError("Unmapped speech control: " + kind)

    s = row["session"]
    original = s.get("original_events", {})
    mic = [list(map(float, v)) for v in s["input_speech_intervals"]]
    intervals = s["motion_intervals"]
    clock_offset = float(s.get("microphone_prefix_already_in_event_ledger_seconds", 0.2))
    fps = float(s["motion_fps"])

    def frame_t(frame):
        return float(frame) / fps + clock_offset

    specials = []
    for name in ("control_command_events", "backchannel_events"):
        for j, c in enumerate(original.get(name, [])):
            a = frame_t(c["speech_start_frame"])
            match = min(mic, key=lambda v: abs(v[0] - a)) if mic else [a, a]
            if abs(match[0] - a) > 0.05:
                raise ValueError("Original control clock does not match microphone ledger")
            specials.append((match[0], match[1]))
            turn = int(c["turn_index"])
            old = f"motion:{rid}:turn{turn}"
            kind = "interruption" if name == "control_command_events" else "backchannel"
            add(
                "motion",
                kind,
                match,
                [dict(type="stop" if kind == "interruption" else "continue", target=old)],
                subtype="stop-only" if kind == "interruption" else None,
                refs=[f"/session/original_events/{name}/{j}"],
                target=old,
                old_target=old,
                valid_until=duration,
                quality_expected=False,
            )
    for j, c in enumerate(original.get("third_party_interference_intervals", [])):
        a, b = float(c["start_seconds"]), float(c["end_seconds"])
        turn = next((i for i, (l, r) in enumerate(intervals) if l <= a < r), None)
        old = f"motion:{rid}:turn{turn}" if turn is not None else f"motion:{rid}:none"
        add(
            "motion",
            "third-party",
            [a, b],
            [dict(type="continue", target=old)],
            refs=[f"/session/original_events/third_party_interference_intervals/{j}"],
            target=old,
            valid_until=duration,
            quality_expected=False,
            reference_overlap_present=turn is not None,
        )
    commands = [
        v
        for v in mic
        if not any(abs(v[0] - x) < 0.05 and abs(v[1] - y) < 0.05 for x, y in specials)
    ]
    disfluency = {
        int(c["turn_index"]): (j, c) for j, c in enumerate(original.get("disfluency_events", []))
    }
    used = set()
    for turn, (motion_start, motion_end) in enumerate(intervals):
        candidates = [
            (i, v) for i, v in enumerate(commands) if i not in used and v[0] < motion_start + 1e-6
        ]
        if not candidates:
            raise ValueError("Cannot map original instruction to motion round")
        i, (a, b) = candidates[-1]
        used.add(i)
        t = "turn-taking"
        sub = None
        ops = []
        old = None
        changed = False
        if turn in disfluency:
            j, c = disfluency[turn]
            t = "pause" if c["subtype"] == "silent-pause" else "hesitation"
            changed = bool(c.get("provisional_instruction"))

            complete = frame_t(c["final_intent_complete_frame"])
            if abs(complete - b) > 0.08:
                raise ValueError("Disfluency completion clock mismatch")
            roles = [p["role"] for p in c.get("components", [])]
            if "final-prefix" in roles:
                ops.append(dict(type="wait", target=f"motion:{rid}:turn{turn}", window=[a, b]))
        elif s["interaction_task"] == "interruption" and turn > 0 and a < intervals[turn - 1][1]:
            t = "interruption"
            sub = "replace"
            old = f"motion:{rid}:turn{turn - 1}"
            ops.append(dict(type="stop", target=old))
            changed = True
        target = f"motion:{rid}:turn{turn}"
        ops.append(dict(type="start", target=target))
        refs = [f"/session/turn_motion_names/{turn}", f"/session/motion_intervals/{turn}"]
        event = add(
            "motion",
            t,
            [a, b],
            ops,
            subtype=sub,
            refs=refs,
            target=target,
            old_target=old,
            final_intent_changed=changed,
            valid_until=duration,
            quality_expected=True,
            motion_window_ref=f"/session/motion_intervals/{turn}",
            source_take_ref=f"/session/turn_motion_names/{turn}",
            original_turn_index=turn,
        )
        if turn in disfluency:
            event["refs"].append(
                f"/session/original_events/disfluency_events/{disfluency[turn][0]}"
            )

    motion_starts = [
        e for e in events if e["branch"] == "motion" and any(o["type"] == "start" for o in e["ops"])
    ]
    for i, e in enumerate(sorted(motion_starts, key=lambda x: x["span"][0])):
        future = [x["span"][0] for x in motion_starts if x["span"][0] > e["span"][0] + 1e-6]
        if future:
            e["valid_until"] = min(future)
    return events


def validate_annotations(events):
    ids = set()
    for e in events:
        validate_event(e)
        if e["event_id"] in ids:
            raise ValueError("Duplicate event ID")
        ids.add(e["event_id"])
    return dict(
        events=len(events), human_reviewed=sum(e.get("human_reviewed", False) for e in events)
    )
