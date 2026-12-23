"""Apply the frozen reference recognizer to measured HFD output schedules."""

from .motion_detection.task_rules import detect
from .motion_detection.rescue import STANDARD, supported_best
from .motion_detection.competition import arbitrate_session, intersect_spans
from .motion_detection.fragments import filter_fragments, paths_from_cache


def fixed_rule(cache, qwen=None):
    for mode in ["selected", "uniform"]:
        prediction, evidence = detect(
            cache, cache["times"], cache["until"], STANDARD, mode=mode, refine=True
        )
        if prediction:
            return prediction, dict(route=mode, evidence=evidence)
    prediction, evidence = supported_best(cache)
    if prediction:
        return prediction, dict(route="supported_best", evidence=evidence)
    if qwen is not None:
        return qwen, dict(route="frozen_qwen_fallback")
    return [], dict(route="qwen_pending", reason="no_acceptable_reference_or_local_support")


def resolve_session(predictions, caches):
    keys = list(predictions)
    has_overlap = any(
        intersect_spans(predictions[k], predictions[u])
        for i, k in enumerate(keys)
        for u in keys[i + 1 :]
    )
    ownership = (
        arbitrate_session(predictions, caches)
        if has_overlap
        else dict(predictions=predictions, changes=[], unknown=[])
    )
    result = {}
    diagnostics = {}
    paths = {}
    for k, pred in ownership["predictions"].items():
        paths[k] = paths_from_cache(caches[k])
        result[k], diagnostics[k] = filter_fragments(pred, paths[k])
    return result, paths, dict(ownership=ownership, fragment_filter=diagnostics)
