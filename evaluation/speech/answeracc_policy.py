"""Exclude unresolved AnswerAcc labels from this metric only.

Keep the original judge decisions and every physical audio observation. Missing
or incomplete answers already scored 0 by the base scorer remain in the metric.
Other quality metrics keep their own original samples, denominators and CIs.
"""

from hfd_bench.metrics.speech_quality import summarize_speech as _base_summary

POLICY = "answeracc_exclude_unresolved_only_v1_20261104"


def summarize_speech(rows, *, bootstrap=0, seed=0):
    rows = list(rows)
    result = _base_summary(rows, bootstrap=bootstrap, seed=seed)
    eligible = [r for r in rows if r.get("AnswerAcc") is not None]
    excluded = [r for r in rows if r.get("AnswerAcc") is None]
    for row in excluded:
        decision = row.get("answer_decision") or {}
        raw = (decision.get("judge") or {}).get("raw_response") or {}
        if raw.get("parse_error"):
            raise ValueError(
                "Repair judge execution/format errors before aggregation: " + row["event_id"]
            )
    if excluded:
        known = _base_summary(eligible, bootstrap=bootstrap, seed=seed)
        answer = dict(known["metrics"]["AnswerAcc"])

        answer.update(
            n_expected=len(rows),
            n_excluded=len(excluded),
            coverage_percent=100 * len(eligible) / len(rows) if rows else None,
            exclusion_policy=POLICY,
        )
        result["AnswerAcc_full_expected_bounds_percent"] = result["AnswerAcc_bounds_percent"]
        result["metrics"]["AnswerAcc"] = answer
        point = answer["value"]
        result["AnswerAcc_bounds_percent"] = [point, point] if point is not None else None
    else:
        result["metrics"]["AnswerAcc"].update(n_excluded=0, exclusion_policy=POLICY)
    result["AnswerAcc_exclusions"] = dict(
        policy=POLICY,
        expected_QA=len(rows),
        eligible_QA=len(eligible),
        excluded_QA=len(excluded),
        event_ids=[r["event_id"] for r in excluded],
        scope="AnswerAcc numerator and denominator only; other metrics unchanged",
    )
    return result
