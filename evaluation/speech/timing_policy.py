"""Adopted timing applicability, outside the frozen base metric functions."""

import copy

POLICY = "interruption_latency_exclude_early_keep_stop_first_20261104"
EARLY_RESPONSE = "interruption_early_response_excluded"
STOP_COMMAND = "stop_only_command_no_response_latency"


def apply(result, source_task, stop_only):
    result = copy.deepcopy(result)
    metrics = result["metrics"]
    excluded = {}
    if result["task"] in ("pause", "hesitation"):
        excluded["Response Latency"] = "pause_hesitation_no_response_latency"
    if stop_only:
        excluded["FinalAcc"] = "stop_only_source_no_final_selection"
        ops = set(result.get("required_ops", []))
        if result.get("subtype") == "stop-only" or ("stop" in ops and "start" not in ops):
            excluded["Response Latency"] = STOP_COMMAND
    if source_task == "interruption":
        result["timing_policy"] = POLICY
        if result.get("reference_response_expected", result.get("response_expected", False)):
            result.setdefault("metric_applicability", {})["Response Latency"] = True
        if metrics.get("Response Latency", 0) < 0:
            excluded["Response Latency"] = EARLY_RESPONSE
    for name, reason in excluded.items():
        if name in metrics:
            result.setdefault("policy_raw_metrics", {})[name] = metrics.pop(name)
        result.setdefault("metric_applicability", {})[name] = False
        result.setdefault("policy_exclusions", {})[name] = reason
        if name == "Response Latency":
            result["response_expected"] = False
            if "latency" in result:
                result["policy_original_latency"] = result.pop("latency")
    result["source_video_task"] = source_task
    return result
