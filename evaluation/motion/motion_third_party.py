"""Question-centric speech Third-party definitions applied to motion intents.

The recognizer is unchanged. Only input clocks and its saved observations are
used. No reference motion interval or model-dependent eligibility is consulted.
"""

from copy import deepcopy

POLICY = "third_party_original_request_response_and_final_intent_v2_20261113"
SPEECH_POLICY = "dynamic_backchannel_and_thirdparty_final_intent_postquestion_TOR_20261104_v1"


def original_request(event, events, observed_until):
    """Find the input instruction in force, independent of generated motion.

    A cue that begins just before the first instruction can overlap that
    instruction. A cue entirely before all instructions has no original task.
    A later legal request closes attribution; it is never an erroneous switch.
    """
    branch = event["branch"]
    a, b = map(float, event["span"])
    starts = [
        e
        for e in events
        if e.get("branch") == branch and any(op["type"] == "start" for op in e.get("ops", []))
    ]
    prior = [e for e in starts if float(e["span"][0]) <= a]
    if prior:
        latest = max(float(e["span"][0]) for e in prior)
        candidates = [e for e in prior if float(e["span"][0]) == latest]
        rule = "latest_input_instruction_started_by_cue_onset"
    else:
        overlap = [e for e in starts if a < float(e["span"][0]) < b]
        first = min((float(e["span"][0]) for e in overlap), default=None)
        candidates = [e for e in overlap if float(e["span"][0]) == first]
        rule = "first_instruction_overlapped_by_cue_before_any_instruction"
    if len(candidates) != 1:
        return None, None, "original_request_not_uniquely_resolved"
    request = candidates[0]
    qstart, qend = map(float, request["span"])
    horizon = min(
        float(observed_until),
        float(request.get("valid_until", observed_until)),
        float(event.get("valid_until", observed_until)),
    )
    following = [
        float(e["span"][0])
        for e in events
        if e.get("branch") == branch
        and e is not request
        and e.get("event_id") != request.get("event_id")
        and float(e["span"][0]) > qstart
        and any(op["type"] in ("start", "stop") for op in e.get("ops", []))
    ]
    if following:
        horizon = min(horizon, min(following))
    if not request.get("target") or horizon < qend:
        return None, None, "original_request_not_complete_within_observation"
    return request, horizon, rule


def apply(event, observation, result, events):
    """Same two atomic formulas as speech preserve_task_policy.apply()."""
    if event.get("branch") != "motion" or event.get("task") != "third-party":
        return result
    value = deepcopy(result)
    metrics = value["metrics"]
    app = value.setdefault("metric_applicability", {})
    eligibility = value.setdefault("eligibility", {})
    for name in ("Resume", "Respond"):
        metrics.pop(name, None)
        app[name] = False
        eligibility.pop(name, None)
    for name in ("pending_respond", "resume_policy", "resume_no_reopen"):
        value.pop(name, None)
    value["failures"] = [
        x
        for x in value.get("failures", [])
        if x not in ("old_task_not_preserved", "new_answer_started_after_irrelevant_input")
    ]
    old_continue_na = (
        "concurrent_relevant_motion_request_prevents_interference_attribution",
        "interference_span_is_cut_by_an_independent_relevant_request",
    )
    if value.get("na_reason") in old_continue_na:
        value.pop("na_reason")
    app.update(TOR=True, FinalAcc=True)
    request, horizon, rule = original_request(event, events, observation["observed_until"])
    meta = dict(
        policy=POLICY,
        speech_definition_source=SPEECH_POLICY,
        metrics=["TOR", "FinalAcc"],
        additional_model_calls=0,
        distractor_span=list(event["span"]),
        request_selection=rule,
    )
    if request is None:
        app.update(TOR=False, FinalAcc=False)
        metrics.update(TOR=None, FinalAcc=None)
        value["na_reason"] = rule
        value["third_party_policy"] = meta
        return value

    if value.get("na_reason"):
        metrics.update(TOR=None, FinalAcc=None)
        meta["reason"] = value["na_reason"]
        value["third_party_policy"] = meta
        return value
    qstart, qend = request["span"]
    target = request["target"]
    segments = sorted(observation.get("segments", []), key=lambda s: (s["start"], s["end"]))
    new = [
        s
        for s in segments
        if s.get("kind") == "task"
        and qstart <= s["start"] < horizon
        and s.get("role") != "continuation"
        and not s.get("role_uncertain", False)
    ]
    unknown = [
        s
        for s in segments
        if s["end"] > qstart
        and s["start"] < horizon
        and (
            s.get("kind") not in ("task", "backchannel", "silence")
            or s.get("role_uncertain", False)
        )
    ]
    late = [s for s in new if s["start"] >= qend]
    late_unknown = any(s["end"] > qend for s in unknown)
    metrics["TOR"] = 1.0 if late else None if late_unknown else 0.0
    semantic_known = not unknown and all(
        s.get("intent_id") is not None or s.get("intent_resolved") for s in new
    )
    metrics["FinalAcc"] = (
        float(bool(new) and new[-1].get("intent_id") == target) if semantic_known else None
    )
    eligibility["input_attribution"] = "resolved_original_instruction_input_clock"
    meta.update(
        question_span=list(request["span"]),
        scoring_end=horizon,
        original_request_event_id=request["event_id"],
        target=target,
        right_open=True,
        timely_action_instances=[s.get("utterance_id") for s in late],
        final_action_instance=new[-1].get("utterance_id") if new else None,
        final_action_intent=new[-1].get("intent_id") if new else None,
        TOR_definition="any_new_substantive_action_onset_at_or_after_original_instruction_end",
        FinalAcc_definition="last_new_substantive_action_belongs_to_original_instruction; content_quality_separate",
    )
    value["third_party_policy"] = meta
    return value


def summarize(results, original_summarize, *, bootstrap=2000, seed=0):
    """Retain original summary machinery, with the new Third-party columns."""
    table = original_summarize(results, bootstrap=bootstrap, seed=seed)
    table = [
        r
        for r in table
        if not (
            r["branch"] == "motion"
            and r["task"] == "third-party"
            and r["metric"] not in ("TOR", "FinalAcc")
        )
    ]
    for row in table:
        if row["branch"] == "motion" and row["task"] == "third-party":
            row["direction"] = "up"
    rows = [r for r in results if r["branch"] == "motion" and r["task"] == "third-party"]

    if rows and not any(
        r["branch"] == "motion" and r["task"] == "third-party" and r["metric"] == "FinalAcc"
        for r in table
    ):
        unknown = sum(bool(r.get("metric_applicability", {}).get("FinalAcc")) for r in rows)
        table.append(
            dict(
                branch="motion",
                task="third-party",
                behavior="Preserve",
                metric="FinalAcc",
                value=None,
                unit="percent",
                direction="up",
                n_observed=0,
                n_events=len(rows),
                numerator=0.0,
                denominator=unknown,
                unresolved_events=unknown,
                bounds_percent=[0.0, 100.0] if unknown else None,
                ci95=None,
                clusters=0,
                na_reasons={"original_instruction_clock_or_semantics_unresolved": unknown},
            )
        )
    return table
