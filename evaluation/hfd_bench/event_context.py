"""Scoring eligibility from independent input events; no model-dependent GT edits."""

from copy import deepcopy


def contextual_event(event, events, observed_until):
    e = deepcopy(event)
    a, b = e["span"]
    changes = [
        x
        for x in events
        if x["branch"] == e["branch"]
        and x["event_id"] != e["event_id"]
        and any(o["type"] in ("start", "stop") for o in x["ops"])
    ]
    horizon = float(e.get("valid_until", observed_until))
    if abs(horizon - observed_until) < 1e-6:
        horizon = observed_until
    future = [x["span"][0] for x in changes if x["span"][0] > a + 1e-6]
    if future:
        horizon = min(horizon, min(future))
    e["valid_until"] = horizon
    e["evaluation_context"] = dict(
        source_target=event.get("target"),
        source_horizon=event.get("valid_until"),
        effective_horizon=horizon,
        rule="End attribution at the next independent relevant input; never blame a legal later switch on an irrelevant input.",
    )
    if "continue" in {o["type"] for o in e["ops"]} and e["branch"] == "motion":
        starts = [
            x
            for x in changes
            if any(o["type"] == "start" for o in x["ops"]) and x["span"][0] <= a + 1e-6
        ]
        latest = max(starts, key=lambda x: x["span"][0]) if starts else None
        if latest and latest["span"][1] > a + 1e-6:
            e["eligibility_na_reason"] = (
                "concurrent_relevant_motion_request_prevents_interference_attribution"
            )
        elif latest:
            stopped = [
                x
                for x in changes
                if x.get("subtype") == "stop-only" and latest["span"][0] < x["span"][0] <= a
            ]
            if not stopped:
                e["target"] = latest["target"]
                e["evaluation_context"]["current_intent_from_input_event"] = latest["event_id"]
                e["allow_pending_initial_response"] = True
        if horizon < b - 1e-6:
            e["eligibility_na_reason"] = (
                "interference_span_is_cut_by_an_independent_relevant_request"
            )
    return e
