"""Frozen original pure canonical formatter; no model selection or generation."""

from collections import Counter
import statistics
from types import SimpleNamespace

LAYOUT = [
    ("turn-taking", "TOR"),
    ("interruption", "TOR"),
    ("interruption", "Respond"),
    ("interruption", "Stop Latency"),
    ("interruption", "FinalAcc"),
    ("backchannel", "TOR"),
    ("backchannel", "Resume"),
    ("pause", "TOR_pre"),
    ("pause", "TOR_post"),
    ("hesitation", "TOR_pre"),
    ("hesitation", "TOR_post"),
    ("hesitation", "FinalAcc"),
    ("third-party", "TOR"),
    ("third-party", "FinalAcc"),
]


def key(task, metric):
    return task + "/" + metric


def upward(task, metric):
    return (
        "Latency" not in metric
        and metric != "TOR_pre"
        and not (task == "backchannel" and metric == "TOR")
    )


def cells(events):
    out = {}
    for task, metric in LAYOUT:
        chosen = [r for r in events if r["task"] == task]
        vv = [float(r["metrics"][metric]) for r in chosen if r["metrics"].get(metric) is not None]

        def missing_required(r):
            if r["metrics"].get(metric) is not None:
                return False
            if "Latency" not in metric:
                return bool(r.get("metric_applicability", {}).get(metric))
            if metric == "Response Latency":
                return bool(r.get("response_expected"))
            return bool(r.get("reference_stop_expected") and r.get("overlap"))

        u = sum(missing_required(r) for r in chosen)
        if vv or u:
            out[key(task, metric)] = dict(
                values=vv,
                unknown=u,
                observed=len(vv),
                applicable=len(vv) + u,
                task=task,
                metric=metric,
            )
    return out


metrics = SimpleNamespace(cells=cells, upward=upward)
MODELS = {}


def reported_statistic(cell):

    if not cell:
        return None
    if "Latency" in cell["metric"]:
        return statistics.median(cell["values"]) if cell["values"] else None
    if cell["unknown"]:
        return None
    return statistics.mean(cell["values"]) if cell["values"] else None


def rate_diagnostics(cell):
    if not cell or "Latency" in cell["metric"]:
        return {}
    values = cell["values"]
    total = cell["applicable"]
    known = sum(values)
    return dict(
        numerator=known,
        diagnostic_known_subset_percent=100 * known / len(values) if values else None,
        bounds_percent=[100 * known / total, 100 * (known + cell["unknown"]) / total]
        if total
        else None,
        unresolved_events=cell["unknown"],
        main_value_requires_all_applicable_events_resolved=True,
    )


def comparison_rows(items):
    result = []
    for mod, models in MODELS.items():
        for model in models:
            ev = [e for item in items for e in item["events"][mod].get(model, [])]
            cells = metrics.cells(ev)
            values = []
            incomplete = Counter()
            for item in items:
                for key, cell in metrics.cells(item["events"][mod].get(model, [])).items():
                    if cell["unknown"] and "Latency" not in cell["metric"]:
                        incomplete[key] += 1
            for task, metric in LAYOUT:
                c = cells.get(task + "/" + metric)
                value = reported_statistic(c)
                pending = incomplete[task + "/" + metric]
                reasons = Counter()
                if pending:
                    for item in items:
                        for event in item["events"][mod].get(model, []):
                            if event["task"] != task or event["metrics"].get(metric) is not None:
                                continue
                            if "Latency" in metric:
                                required = (
                                    event.get("response_expected")
                                    if metric == "Response Latency"
                                    else event.get("reference_stop_expected")
                                    and event.get("overlap")
                                )
                                if required:
                                    reasons[
                                        event.get("latency", {}).get("reason")
                                        or "latency_not_observed"
                                    ] += 1
                            elif event.get("metric_applicability", {}).get(metric):
                                reason = event.get("eligibility", {}).get(metric)
                                if not reason:
                                    reason = (
                                        "intent_assignment_unavailable"
                                        if not event.get("eligibility", {}).get(
                                            "semantic_detection_complete", True
                                        )
                                        else "metric_unresolved"
                                    )
                                reasons[str(reason)] += 1
                partial = value * (1 if "Latency" in metric else 100) if value is not None else None
                diagnostic = rate_diagnostics(c)
                if partial is None and diagnostic.get("unresolved_events"):
                    partial = diagnostic["diagnostic_known_subset_percent"]
                values.append(
                    dict(
                        task=task,
                        metric=metric,
                        value=None if pending and "Latency" not in metric else partial,
                        partial_value=partial,
                        latency_observed_only="Latency" in metric,
                        pending_sessions=pending,
                        missing_reasons=dict(reasons),
                        observed=c["observed"] if c else 0,
                        unknown=c["unknown"] if c else 0,
                        denominator=c["applicable"] if c else 0,
                        best=False,
                    )
                )
                values[-1].update(diagnostic)
                if "Latency" in metric:
                    chosen = [event for event in ev if event["task"] == task]
                    censor_key = "stop" if metric == "Stop Latency" else "latency"
                    values[-1]["censored_events"] = sum(
                        event.get(censor_key, {}).get("censored") is True for event in chosen
                    )
                    values[-1]["latency_unresolved_events"] = sum(
                        event["metrics"].get(metric) is None
                        and bool(
                            event.get("response_expected")
                            if metric == "Response Latency"
                            else event.get("reference_stop_expected")
                            and event.get("overlap") is True
                        )
                        and event.get(censor_key, {}).get("censored") is not True
                        for event in chosen
                    )
            actual = sum(bool(item["events"][mod].get(model)) for item in items)
            if actual != len(items):
                for value in values:
                    value["partial_value"] = (
                        value["value"] if value["value"] is not None else value["partial_value"]
                    )
                    value["value"] = None
                    value["best"] = False
                    value["missing_session_records"] = len(items) - actual
                    value["missing_reasons"]["missing_session_record"] = len(items) - actual
                    value["pending_sessions"] += len(items) - actual
            result.append(
                dict(
                    modality=mod,
                    model=model,
                    cells=values,
                    session_cohort=len(items),
                    actual_session_records=actual,
                    all_selected_sessions_present=actual == len(items),
                )
            )
    for mod in MODELS:
        rows = [r for r in result if r["modality"] == mod]
        for i, (task, metric) in enumerate(LAYOUT):
            vals = [r["cells"][i]["value"] for r in rows if r["cells"][i]["value"] is not None]
            if not vals or any(r["cells"][i]["pending_sessions"] for r in rows):
                continue
            best = (max if metrics.upward(task, metric) else min)(vals)
            for r in rows:
                r["cells"][i]["best"] = (
                    r["cells"][i]["value"] is not None and abs(r["cells"][i]["value"] - best) < 1e-9
                )
    return result
