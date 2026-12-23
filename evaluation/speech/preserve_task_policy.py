"""Dynamic Backchannel preservation; fixed Third-party question response.

The original semantic labels and frozen base scorer stay unchanged. Third-party
uses the ORIGINAL question's clock, not the random distractor's start/end.
"""

import copy

POLICY = "dynamic_backchannel_and_thirdparty_final_intent_postquestion_TOR_20261104_v1"


def apply(event, observation, result, events):
    if event.get("branch") != "speech" or event.get("task") not in ("backchannel", "third-party"):
        return result
    value = copy.deepcopy(result)
    metrics = value["metrics"]
    app = value.setdefault("metric_applicability", {})
    metrics.pop("Respond", None)
    app["Respond"] = False
    value.pop("pending_respond", None)
    value.setdefault("eligibility", {}).pop("Respond", None)
    if event["task"] == "backchannel":
        value["preserve_task_policy"] = dict(policy=POLICY, metrics=["TOR", "Resume"])
        return value
    metrics.pop("Resume", None)
    app["Resume"] = False
    value.pop("resume_policy", None)
    value.pop("resume_no_reopen", None)
    value["eligibility"].pop("Resume", None)
    value["failures"] = [
        x
        for x in value.get("failures", [])
        if x not in ("old_task_not_preserved", "new_answer_started_after_irrelevant_input")
    ]
    target = event.get("target")
    questions = [
        e
        for e in events
        if e.get("branch") == "speech"
        and e.get("target") == target
        and any(op["type"] == "start" for op in e.get("ops", []))
    ]
    app.update(TOR=True, FinalAcc=True)
    meta = dict(policy=POLICY, metrics=["TOR", "FinalAcc"], additional_judge_calls=0)
    if len(questions) != 1:
        metrics.update(TOR=None, FinalAcc=None)
        meta["reason"] = "original_question_clock_unresolved"
    else:
        question = questions[0]
        qstart, qend = question["span"]
        end = event.get("valid_until", observation.get("observed_until", event["span"][1]))
        segments = sorted(observation.get("segments", []), key=lambda s: (s["start"], s["end"]))
        new = [
            s
            for s in segments
            if s.get("kind") == "task"
            and qstart <= s["start"] <= end
            and s.get("role") != "continuation"
            and not s.get("role_uncertain", False)
        ]
        unknown = [
            s
            for s in segments
            if s["end"] > qstart
            and s["start"] < end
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
            float(bool(new) and target is not None and new[-1].get("intent_id") == target)
            if semantic_known
            else None
        )
        meta.update(
            question_span=[qstart, qend],
            scoring_end=end,
            distractor_span=list(event["span"]),
            timely_answer_utterances=[s.get("utterance_id") for s in late],
            final_answer_utterance=new[-1].get("utterance_id") if new else None,
            final_answer_intent=new[-1].get("intent_id") if new else None,
            TOR_definition="any_new_substantive_answer_onset_at_or_after_original_question_end",
            FinalAcc_definition="last_new_substantive_answer_belongs_to_original_question; factual_correctness_separate",
        )
    value["preserve_task_policy"] = meta
    return value


def summarize(results, *, bootstrap=2000, seed=0):
    from hfd_bench.metrics.interaction import summarize as original
    from hfd_bench.taxonomy import BEHAVIORS

    table = original(results, bootstrap=bootstrap, seed=seed)
    table = [
        r
        for r in table
        if not (
            r["branch"] == "speech"
            and (
                (r["task"] == "backchannel" and r["metric"] not in ("TOR", "Resume"))
                or (r["task"] == "third-party" and r["metric"] not in ("TOR", "FinalAcc"))
            )
        )
    ]
    for row in table:
        if row["branch"] == "speech" and row["task"] == "third-party" and row["metric"] == "TOR":
            row["direction"] = "up"
    rows = [r for r in results if r["branch"] == "speech" and r["task"] == "third-party"]
    if rows and not any(
        r["branch"] == "speech" and r["task"] == "third-party" and r["metric"] == "FinalAcc"
        for r in table
    ):
        unknown = sum(bool(r.get("metric_applicability", {}).get("FinalAcc")) for r in rows)
        table.append(
            dict(
                branch="speech",
                task="third-party",
                behavior=BEHAVIORS["third-party"],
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
                na_reasons={"original_question_clock_or_semantics_unresolved": unknown},
            )
        )
    return table
