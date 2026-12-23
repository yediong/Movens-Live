"""Pending first-answer Respond for Backchannel/Third-party.

Reuse the original repository's saved substantive/intent labels and timestamps.
No additional judge, ASR, audio alignment, factual scoring, or role repair.
Frozen base metrics, including Interruption Respond, are left intact.
"""

import copy

POLICY = "backchannel_thirdparty_pending_respond_original_semantics_v1_20261104"
TASKS = ("backchannel", "third-party")


def apply(event, observation, result, events):
    if event.get("branch") != "speech" or event.get("task") not in TASKS or result.get("na_reason"):
        return result
    value = copy.deepcopy(result)
    a, _ = event["span"]
    end = event.get("valid_until", observation.get("observed_until", event["span"][1]))
    target = event.get("target")
    segments = observation.get("segments", [])
    questions = [
        q
        for q in events
        if q.get("branch") == "speech"
        and q.get("target") == target
        and q["span"][0] <= a
        and any(op["type"] == "start" for op in q["ops"])
    ]
    prior = [s for s in segments if s["start"] < a and s.get("kind") == "task"]
    prior_unknown = [
        s
        for s in segments
        if s["start"] < a
        and (
            s.get("kind") not in ("task", "backchannel", "silence")
            or s.get("role_uncertain", False)
        )
    ]
    matching = [
        s
        for s in segments
        if s.get("kind") == "task"
        and target is not None
        and s.get("intent_id") == target
        and a <= s["start"] <= end
        and not s.get("role_uncertain", False)
    ]
    after_unknown = [
        s
        for s in segments
        if s["end"] > a
        and s["start"] < end
        and (
            s.get("kind") not in ("task", "backchannel", "silence")
            or s.get("role_uncertain", False)
            or (
                s.get("kind") == "task"
                and s.get("intent_id") is None
                and not s.get("intent_resolved")
            )
        )
    ]
    question_end = questions[0]["span"][1] if len(questions) == 1 else None
    eligible = None
    response = None
    if question_end is not None and question_end > a + 1e-6:
        eligible = False
        reason = "pending_respond_question_not_complete"
    elif prior:
        eligible = False
        reason = "pending_respond_substantive_output_already_started"
    elif question_end is None:
        reason = "pending_respond_original_question_timing_unresolved"
    elif prior_unknown:
        reason = "pending_respond_pre_cue_substantive_state_unresolved"
    else:
        eligible = True
        if matching:
            response = 1.0
            reason = "pending_respond_target_answer_after_cue"
        elif after_unknown:
            reason = "pending_respond_post_cue_ownership_unresolved"
        else:
            response = 0.0
            reason = "pending_respond_no_identified_substantive_target_answer"
    value["metrics"]["Respond"] = response
    value.setdefault("metric_applicability", {})["Respond"] = eligible is not False
    value.setdefault("eligibility", {})["Respond"] = reason
    value["pending_respond"] = dict(
        policy=POLICY,
        eligible=eligible,
        reason=reason,
        question_end=question_end,
        window=[a, end],
        prior_substantive_utterances=[s.get("utterance_id") for s in prior],
        target_response_utterances=[s.get("utterance_id") for s in matching],
        uncertain_utterances=[s.get("utterance_id") for s in prior_unknown + after_unknown],
        labels="original_repository_saved_semantic_judgments",
        additional_judge_calls=0,
    )
    return value


def summarize(results, *, bootstrap=2000, seed=0):
    """Keep frozen aggregation; expose Respond even with no eligible observations."""
    from hfd_bench.metrics.interaction import summarize as original

    table = original(results, bootstrap=bootstrap, seed=seed)
    for task in TASKS:
        rows = [r for r in results if r["branch"] == "speech" and r["task"] == task]
        if not rows:
            continue
        row = next(
            (
                r
                for r in table
                if r["branch"] == "speech" and r["task"] == task and r["metric"] == "Respond"
            ),
            None,
        )
        if row is None:
            from collections import Counter
            from hfd_bench.taxonomy import BEHAVIORS

            unknown = sum(bool(r.get("metric_applicability", {}).get("Respond")) for r in rows)
            row = dict(
                branch="speech",
                task=task,
                behavior=BEHAVIORS[task],
                metric="Respond",
                value=None,
                unit="percent",
                direction="up",
                n_observed=0,
                n_events=len(rows),
                numerator=0.0,
                denominator=unknown,
                unresolved_events=unknown,
                bounds_percent=[0.0, 100.0] if unknown else None,
                bounds_interpretation="deterministic unresolved-label bounds, not a confidence interval"
                if unknown
                else None,
                diagnostic_known_subset_percent=None,
                p90=None,
                censored=None,
                expected_responses=None,
                observed_responses=None,
                missing_overlap=None,
                reference_expected_responses=None,
                unresolved_responses=None,
                stop_overlap_eligible=None,
                na_reasons=dict(
                    Counter(
                        r.get("na_reason")
                        or r.get("eligibility", {}).get("Respond")
                        or "metric_not_applicable_or_unresolved"
                        for r in rows
                    )
                ),
                ci95=None,
                clusters=0,
            )
            table.append(row)
        row.update(
            missing_overlap=None,
            pending_respond_policy=POLICY,
            eligibility_condition="original_question_complete_and_no_substantive_output_before_cue",
        )
    return table
