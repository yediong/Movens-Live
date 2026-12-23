import numpy as np

from .competition import intersect_spans

PARAMETERS = dict(max_path_error=0.5, path_slack=0.05, continuity_gap=1.0)


def paths_from_cache(cache):
    """Full, actually observed reference matches; no GT boundary is accepted."""
    times = np.asarray(cache["times"])
    until = np.asarray(cache["until"])
    output = {}
    for mode, matches in cache["matches"].items():
        valid = []
        for m in matches:
            a = int(m["start_index"])
            z = a + int(m["length"])
            if a < 0 or z > len(times) or z <= a:
                continue
            if not np.isfinite(m["error"]):
                continue

            if np.any(times[a + 1 : z] > until[a : z - 1] + 1e-7):
                continue
            if np.any(np.abs(np.diff(times[a:z]) - 0.02) > 1e-5):
                continue
            valid.append(
                dict(
                    error=float(m["error"]),
                    span=[float(times[a]), float(until[z - 1])],
                    speed=float(m.get("speed_factor", 1.0)),
                )
            )
        output[mode] = valid
    return output


def filter_fragments(prediction, paths, parameters=PARAMETERS):
    """Remove only disconnected fragments without a reliable full-action path.

    Short pieces inside a reliable path, and pieces connected to them by <=1 s
    observed detection gaps, retain their EXACT boundaries. No gap is filled.
    Separate comparably good full paths are retained: a genuine repeated action
    is not suppressed just because another task has already happened.
    """
    anchors = []
    best_spans = []
    mode_evidence = {}
    for mode, items in paths.items():
        if not items:
            continue
        best = min(items, key=lambda p: p["error"])
        if best["error"] > parameters["max_path_error"]:
            continue
        cutoff = min(parameters["max_path_error"], best["error"] + parameters["path_slack"])
        accepted = [m["span"] for m in items if m["error"] <= cutoff + 1e-12]
        anchors.extend(accepted)
        best_spans.append(best["span"])
        mode_evidence[mode] = dict(best_error=best["error"], cutoff=cutoff, accepted_paths=accepted)
    if not anchors:
        return prediction, dict(
            status="unchanged", reason="no_reliable_full_reference_path", modes=mode_evidence
        )
    if len(best_spans) > 1 and any(
        not intersect_spans([a], [b]) for i, a in enumerate(best_spans) for b in best_spans[i + 1 :]
    ):
        return prediction, dict(
            status="unchanged", reason="reference_modes_disagree", modes=mode_evidence
        )
    supported = {i for i, span in enumerate(prediction) if intersect_spans([span], anchors)}
    if not supported and prediction:
        return prediction, dict(
            status="unchanged", reason="no_prediction_supported_by_full_path", modes=mode_evidence
        )
    keep = set(supported)
    while True:
        added = {
            i
            for i, (a, z) in enumerate(prediction)
            if i not in keep
            and any(
                max(a - prediction[j][1], prediction[j][0] - z, 0.0)
                <= parameters["continuity_gap"] + 1e-7
                for j in keep
            )
        }
        if not added:
            break
        keep.update(added)
    kept = [span for i, span in enumerate(prediction) if i in keep]
    removed = [span for i, span in enumerate(prediction) if i not in keep]
    return kept, dict(
        status="filtered" if removed else "unchanged",
        reason="isolated_without_full_action_support" if removed else None,
        modes=mode_evidence,
        removed=removed,
        supported_fragments=sorted(supported),
        continuity_protected_fragments=sorted(keep - supported),
    )
