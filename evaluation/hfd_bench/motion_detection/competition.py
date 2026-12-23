import numpy as np

from .task_rules import mask_spans, merge_spans

PARAMETERS = dict(margin=0.05, dominance=0.5, path_gap=0.1, minimum_path_coverage=0.5)

ASSUMPTION = "single_primary_task_reference"


def subtract_spans(original, removed):
    result = []
    for a, z in original:
        cells = [[a, z]]
        for l, h in removed:
            next_cells = []
            for x, y in cells:
                if h <= x or l >= y:
                    next_cells.append([x, y])
                else:
                    if x < l:
                        next_cells.append([x, l])
                    if h < y:
                        next_cells.append([h, y])
            cells = next_cells
        result.extend(cells)
    return merge_spans(result)


def intersect_spans(first, second):
    return merge_spans(
        [
            [max(a, c), min(z, d)]
            for a, z in first
            for c, d in second
            if min(z, d) > max(a, c) + 1e-9
        ]
    )


def observed_spans(mask, times, until):
    """Never turn a missing real sample into an observed or uncertain interval."""
    t = np.asarray(times)
    u = np.asarray(until)
    mask = np.asarray(mask, bool)
    if not len(t):
        return []
    cuts = np.r_[
        0, np.flatnonzero((t[1:] > u[:-1] + 1e-7) | (np.abs(np.diff(t) - 0.02) > 1e-5)) + 1, len(t)
    ]
    result = []
    for a, z in zip(cuts[:-1], cuts[1:]):
        result.extend(mask_spans(mask[a:z], t[a:z], u[a:z], 0.0, 0.0))
    return result


def score_envelope(cache):
    """All competing tasks use the SAME six-group uniform normalized distance."""
    value = np.full(len(cache["times"]), np.inf)
    for m in cache["matches"]["uniform"]:
        a = m["start_index"]
        z = a + m["length"]
        value[a:z] = np.minimum(value[a:z], m["local_error"])
    return value


def arbitrate_session(predictions, caches, parameters=PARAMETERS, composition_mode=ASSUMPTION):
    if composition_mode != ASSUMPTION:
        raise ValueError(
            "Parallel tasks need independent body-group evidence; this GT-only arbitration cannot be used."
        )
    keys = sorted(caches)
    if len(keys) < 2:
        return dict(predictions=predictions, changes=[], unknown=[], ownership_transitions=0)
    times = np.asarray(caches[keys[0]]["times"])
    until = np.asarray(caches[keys[0]]["until"])
    active = []
    for k in keys:
        if not np.array_equal(times, caches[k]["times"]) or not np.array_equal(
            until, caches[k]["until"]
        ):
            raise ValueError("Competing tasks do not share the actual observation clock")
        active.append(
            np.logical_or.reduce(
                [(times < z - 1e-7) & (until > a + 1e-7) for a, z in predictions[k]]
            )
            if predictions[k]
            else np.zeros(len(times), bool)
        )
    active = np.asarray(active)
    overlap = active.sum(axis=0) > 1
    scores = np.asarray([score_envelope(caches[k]) for k in keys])
    scores = np.where(active, scores, np.inf)
    ordered = np.sort(scores, axis=0)
    with np.errstate(invalid="ignore"):
        gap = ordered[1] - ordered[0]
    winner = np.argmin(scores, axis=0)
    confirmed = np.isfinite(ordered[0]) & (
        (~np.isfinite(ordered[1])) | (gap > parameters["margin"] + 1e-9)
    )
    continuous_conflict = merge_spans(
        [
            [max(a, c), min(z, d)]
            for i, k in enumerate(keys)
            for other in keys[i + 1 :]
            for a, z in predictions[k]
            for c, d in predictions[other]
            if min(z, d) > max(a, c) + 1e-9
        ]
    )
    unknown = intersect_spans(
        observed_spans(overlap & ~confirmed, times, until), continuous_conflict
    )
    output = dict(predictions)
    changes = []
    for i, k in enumerate(keys):
        lost_spans = []
        for j, other in enumerate(keys):
            if i == j:
                continue
            beats = observed_spans(overlap & confirmed & active[i] & (winner == j), times, until)
            lost_spans.extend(
                intersect_spans(intersect_spans(beats, predictions[other]), predictions[k])
            )
        lost_spans = merge_spans(lost_spans)
        removed = merge_spans(lost_spans + intersect_spans(unknown, predictions[k]))
        pruned = []
        matches = caches[k]["matches"]["uniform"]
        best_path = min((m["error"] for m in matches), default=float("inf"))
        for l, h in predictions[k]:
            fraction = sum(z - a for a, z in intersect_spans(lost_spans, [[l, h]])) / (h - l)
            supporting = []
            for m in matches:
                a = m["start_index"]
                z = a + m["length"]
                x = times[a]
                y = until[z - 1]
                if max(0.0, min(h, y) - max(l, x)) >= parameters["minimum_path_coverage"] * (h - l):
                    supporting.append(m["error"])
            path = min(supporting, default=float("inf"))

            if fraction >= parameters["dominance"] and path > best_path + parameters["path_gap"]:
                removed.append([l, h])
                pruned.append(
                    dict(
                        span=[l, h],
                        lost_fraction=min(1.0, fraction),
                        fragment_path=path if np.isfinite(path) else None,
                        best_path=best_path if np.isfinite(best_path) else None,
                    )
                )
        removed = merge_spans(removed)
        output[k] = subtract_spans(predictions[k], removed)
        if removed:
            changes.append(dict(query_id=k, removed=removed, pruned=pruned))
    adjacent = overlap[:-1] & overlap[1:] & (times[1:] <= until[:-1] + 1e-7)
    switches = int(np.sum(adjacent & (winner[1:] != winner[:-1])))
    decisions = []
    for i, k in enumerate(keys):
        intervals = observed_spans(overlap & confirmed & (winner == i), times, until)
        if intervals:
            decisions.append(dict(query_id=k, spans=intervals))
    return dict(
        predictions=output,
        changes=changes,
        unknown=unknown,
        confirmed_winners=decisions,
        ownership_transitions=switches,
    )
