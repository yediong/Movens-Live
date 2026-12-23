"""Frozen motion recognizer -> existing six-task interaction metrics.

Reference schedules, GT annotations and detector observations stay separate.
No interaction formulas are redefined here.
"""

from pathlib import Path
from collections import Counter
import json
import csv
import numpy as np
from .io import write_json, write_jsonl
from .event_context import contextual_event
from .metrics.interaction import evaluate_event, summarize
from .motion_detection.task_rules import merge_spans
from .motion_detection.competition import intersect_spans, observed_spans
from .motion_detection.fragments import PARAMETERS


FROZEN_COMMIT = "5c04cec251cd966eebe37f023194e2bfc1e89ee2"


def cluster_sources(sessions):
    parent = {s["id"]: s["id"] for s in sessions}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    seen = {}
    for s in sessions:
        for t in s["turns"]:
            take = t["source_take"]
            if take in seen:
                parent[find(s["id"])] = find(seen[take])
            else:
                seen[take] = s["id"]
    return {s["id"]: find(s["id"]) for s in sessions}


def accepted_paths(paths):
    output = []
    bests = []
    for mode, items in paths.items():
        if not items:
            continue
        best = min(items, key=lambda x: x["error"])
        if best["error"] > PARAMETERS["max_path_error"]:
            continue
        bests.append(best["span"])
        cut = min(PARAMETERS["max_path_error"], best["error"] + PARAMETERS["path_slack"])
        output.extend(x["span"] for x in items if x["error"] <= cut + 1e-12)
    if len(bests) > 1 and any(
        not intersect_spans([a], [b]) for i, a in enumerate(bests) for b in bests[i + 1 :]
    ):
        return []
    return merge_spans(output)


def task_instances(session, predictions, paths):
    """Join detection holes only within one reference-supported execution.

    A later independently supported full reference occurrence is a new instance.
    An intervening other task prevents two fragments from being called Continue.
    """
    output = []
    diagnostics = []
    for t in session["turns"]:
        k = session["id"] + "__" + t["task_id"]
        spans = merge_spans(predictions.get(k, []))
        anchors = accepted_paths(paths.get(k, {}))
        groups = []
        other = [
            span
            for u in session["turns"]
            if u["task_id"] != t["task_id"]
            for span in predictions.get(session["id"] + "__" + u["task_id"], [])
        ]
        for span in spans:
            if not groups:
                groups.append([span])
                continue
            previous = groups[-1]
            last = previous[-1]
            gap = [last[1], span[0]]
            blocked = bool(intersect_spans([gap], other)) if gap[1] > gap[0] else False
            same_path = any(
                intersect_spans(previous, [a]) and intersect_spans([span], [a]) for a in anchors
            )
            if not blocked and (
                same_path or gap[1] - gap[0] <= PARAMETERS["continuity_gap"] + 1e-7
            ):
                previous.append(span)
            else:
                groups.append([span])
        for i, fragments in enumerate(groups):
            a, z = fragments[0][0], fragments[-1][1]
            proof = [p for p in anchors if intersect_spans(fragments, [p])]
            unresolved_restart = i > 0 and not proof
            output.append(
                dict(
                    start=a,
                    end=z,
                    kind="task",
                    intent_id=f"motion:{session['id']}:turn{t['turn_index']}",
                    task_id=t["task_id"],
                    role="new_task" if i == 0 else "restart",
                    role_uncertain=unresolved_restart,
                    intent_resolved=not unresolved_restart,
                    utterance_id=k + f":instance{i}",
                    active_support_spans=fragments,
                    full_reference_support=proof,
                    right_censored=z >= session["duration"] - 0.020001,
                )
            )
            diagnostics.append(
                dict(
                    query_id=k,
                    instance=i,
                    span=[a, z],
                    support=fragments,
                    full_reference_support=proof,
                    restart_unresolved=unresolved_restart,
                )
            )
    return sorted(output, key=lambda x: (x["start"], x["end"])), diagnostics


def uncertainty_from_caches(session, segments, caches, paths):
    """Unidentified non-neutral motion is UNKNOWN, never an automatic TOR=0."""
    if not caches:
        return [], dict(reason="no_motion_cache", unknown_seconds=None)
    first = next(iter(caches.values()))
    times = np.asarray(first["times"])
    until = np.asarray(first["until"])
    neutral = np.full(len(times), np.nan)
    covered = np.zeros(len(times), bool)
    for c in caches.values():
        if not np.array_equal(times, c["times"]):
            raise ValueError("Recognition caches use different clocks")
        for m in c["matches"].get("uniform", []):
            a = m["start_index"]
            z = a + m["length"]
            value = np.asarray(m["neutral_error"])
            mask = ~np.isfinite(neutral[a:z])
            neutral[a:z][mask] = value[mask]
    for s in segments:
        covered |= (times < s["end"] - 1e-7) & (until > s["start"] + 1e-7)

    for p in paths.values():
        for a, z in accepted_paths(p):
            covered |= (times < z - 1e-7) & (until > a + 1e-7)
    neutral_known = np.isfinite(neutral) & (neutral < 0.1)
    mask = ~covered & ~neutral_known
    intervals = [s for s in observed_spans(mask, times, until) if s[1] - s[0] >= 0.2 - 1e-7]
    return [
        dict(
            start=a,
            end=z,
            kind="unknown",
            reason="unidentified_non_neutral_or_uncovered_reference",
            role_uncertain=True,
        )
        for a, z in intervals
    ], dict(
        unknown_seconds=sum(z - a for a, z in intervals),
        unknown_intervals=intervals,
        cache_neutral_coverage=float(np.mean(np.isfinite(neutral))) if len(times) else 0.0,
        neutral_threshold=0.1,
        minimum_unknown_duration=0.2,
    )


def score_session(session, events, segments, source_group, *, attempted=True, gaps=()):
    horizon = session["duration"]
    output = []
    for event in events:
        e = contextual_event(event, events, horizon)
        e["valid_until"] = min(float(e["valid_until"]), horizon)
        observation = dict(
            supported=True,
            attempted=attempted,
            segments=segments,
            source_group=source_group,
            timing_domain="reference",
        )
        if gaps:
            observation["segments"] = segments + [
                dict(
                    start=a,
                    end=z,
                    kind="unknown",
                    reason="missing_reference_schedule",
                    role_uncertain=True,
                )
                for a, z in gaps
                if z > a + 1e-7
            ]
        result = evaluate_event(e, observation)
        if any(op["type"] == "continue" for op in e["ops"]):
            expected = next(
                (
                    t
                    for t in session["turns"]
                    if e.get("target") == f"motion:{session['id']}:turn{t['turn_index']}"
                ),
                None,
            )
            if expected and expected["session_reference_span"][1] <= e["span"][1] + 1e-7:
                result["metrics"].pop("Resume", None)
                result["metric_applicability"]["Resume"] = False
                result["eligibility"]["Resume"] = (
                    "reference_task_completes_before_interference_ends"
                )
                result["reference_resume_window_end"] = expected["session_reference_span"][1]
                result["failures"] = [
                    x for x in result["failures"] if x != "old_task_not_preserved"
                ]
        result["manifest_id"] = session["id"]
        result["observed_until"] = horizon
        result["reference_not_physical_execution"] = True
        output.append(result)
    return output


def export_summary(out, rows, label, bootstrap=2000):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table = [
        r for r in summarize(rows, bootstrap=bootstrap, seed=260127) if r["branch"] == "motion"
    ]
    write_jsonl(out / "per_event_results.jsonl", rows)
    write_json(out / "metrics.json", table)
    fields = [
        "task",
        "behavior",
        "metric",
        "value",
        "unit",
        "n_observed",
        "n_events",
        "numerator",
        "denominator",
        "unresolved_events",
        "diagnostic_known_subset_percent",
        "bounds_percent",
        "p90",
        "censored",
        "reference_expected_responses",
        "expected_responses",
        "observed_responses",
        "missing_overlap",
        "stop_overlap_eligible",
        "ci95",
        "na_reasons",
    ]
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in table:
            writer.writerow(
                {
                    k: json.dumps(r.get(k), ensure_ascii=False)
                    if isinstance(r.get(k), (dict, list))
                    else r.get(k)
                    for k in fields
                }
            )
    write_json(
        out / "summary.json",
        dict(
            label=label,
            sessions=len({r["manifest_id"] for r in rows}),
            events=len(rows),
            event_counts=dict(Counter(r["task"] for r in rows)),
            recognizer_commit=FROZEN_COMMIT,
            GT_labels_automatic=True,
            reference_not_execution=True,
            rate_NA_with_unresolved=True,
            closed_session_reference_candidates=True,
        ),
    )
    return table
