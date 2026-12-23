from pathlib import Path

import json

import numpy as np

from scipy.fft import rfft, irfft, next_fast_len

from scipy.ndimage import uniform_filter1d

from scipy.spatial import cKDTree

from scipy.spatial.distance import cdist

from scipy.signal import find_peaks

GROUPS = ("root", "torso", "left_arm", "right_arm", "left_leg", "right_leg")

JOINTS = {"torso": 3, "left_arm": 7, "right_arm": 7, "left_leg": 6, "right_leg": 6}

JOINT_INDEX = {
    "left_leg": list(range(0, 6)),
    "right_leg": list(range(6, 12)),
    "torso": list(range(12, 15)),
    "left_arm": list(range(15, 22)),
    "right_arm": list(range(22, 29)),
}

FLOORS = {
    "root": [0.10, 0.25, 0.25, 0.20, 0.5, 0.25, 0.25],
    "torso": [0.25] * 3 + [0.10] * 3,
    "left_arm": [0.35] * 7 + [0.15] * 3,
    "right_arm": [0.35] * 7 + [0.15] * 3,
    "left_leg": [0.30] * 6 + [0.12] * 3,
    "right_leg": [0.30] * 6 + [0.12] * 3,
}


def feature_columns(group):
    if group == "root":
        return np.asarray([0, 1, 2, 3, 6, 7, 8])
    n = JOINTS[group]
    return np.r_[np.arange(n), np.arange(2 * n, 2 * n + 3)]


def prepare_scales(old):
    result = {}
    for g in GROUPS:
        raw = np.asarray(old["groups"][g]["scale"], float)[feature_columns(g)]
        result[g] = np.maximum(raw, np.asarray(FLOORS[g], float))
    return result


def positions(features, scales):
    """Use recorded heading-local features; no arbitrary joint reorder."""
    out = {}
    for g in GROUPS:
        values = np.asarray(features["groups"][g], float)[:, feature_columns(g)]

        cuts = np.r_[0, np.flatnonzero(np.diff(features["times"]) > 0.02001) + 1, len(values)]
        smoothed = np.empty_like(values)
        for a, z in zip(cuts[:-1], cuts[1:]):
            smoothed[a:z] = uniform_filter1d(values[a:z], size=5, axis=0, mode="nearest")
        out[g] = smoothed / scales[g]
    return out


def resample_profile(values, length):
    if len(values) < 2 or length < 2:
        raise ValueError("At least two actual reference samples required")
    x = np.linspace(0.0, 1.0, len(values))
    t = np.linspace(0.0, 1.0, length)
    return np.column_stack([np.interp(t, x, values[:, k]) for k in range(values.shape[1])])


def sliding_rms(query, reference):
    """Exact direct phase error for every equal-length window, via FFT."""
    x = np.asarray(query, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if x.ndim != 2 or r.ndim != 2 or x.shape[1] != r.shape[1]:
        raise ValueError("Feature dimension mismatch")
    n, l = len(x), len(r)
    if l < 2:
        raise ValueError("Reference too short")
    if n < l:
        return np.empty(0)
    size = next_fast_len(n + l - 1)
    corr = irfft(np.sum(rfft(x, size, axis=0) * rfft(r[::-1], size, axis=0), axis=1), size)[
        l - 1 : n
    ]
    sums = np.r_[0.0, np.cumsum(np.square(x).sum(axis=1))]
    cost = (sums[l:] - sums[:-l] + np.square(r).sum() - 2 * corr) / (l * x.shape[1])
    return np.sqrt(np.maximum(0.0, cost))


def observable_windows(times, until, length):
    """No interpolation or scoring across a missing published sample."""
    t = np.asarray(times)
    u = np.asarray(until)
    n = len(t)
    if length > n:
        return np.zeros(0, bool)
    edge = (np.abs(np.diff(t) - 0.02) > 1e-5) | (u[:-1] < t[1:] - 1e-7)
    prefix = np.r_[0, np.cumsum(edge)]
    return (prefix[length - 1 :] - prefix[: n - length + 1]) == 0


def neutral_distances(features, scales, bank):
    """Joint-space listening references, plus explicit static-root evidence."""
    q = np.asarray(features["qpos"], float)
    out = {}
    root = np.asarray(features["groups"]["root"], float)[:, feature_columns("root")].copy()
    root[:, 0] -= 0.775
    out["root"] = np.sqrt(np.mean(np.square(root / scales["root"]), axis=1))
    for g, ix in JOINT_INDEX.items():
        scale = scales[g][: len(ix)]
        tree = cKDTree(np.asarray(bank[:, ix], float) / scale)
        out[g] = tree.query(q[:, 7 + np.asarray(ix)] / scale, workers=1)[0] / np.sqrt(len(ix))
    return out


def task_weights(profile, neutral, other_profiles=()):
    """Select discriminative groups from exemplars, without query GT labels."""
    scores = []
    for g in GROUPS:
        r = resample_profile(profile[g], 64)

        rivals = [float(np.mean(np.square(neutral[g])))]
        for other in other_profiles:
            z = resample_profile(other[g], 64)
            rivals.append(float(np.mean(np.min(cdist(r, z, "sqeuclidean"), axis=1))) / r.shape[1])
        scores.append(np.sqrt(max(0.0, min(rivals))))
    score = np.asarray(scores)
    order = np.argsort(score)[::-1]
    chosen = [i for i in order[:3] if score[i] >= max(0.12, 0.40 * score[order[0]])]
    if not chosen:
        chosen = [int(order[0])]
    weights = np.zeros(len(GROUPS))
    weights[chosen] = np.maximum(score[chosen], 0.01)
    weights /= weights.sum()
    return weights, dict(zip(GROUPS, score.tolist()))


def combine(group_values, weights):
    return np.sqrt(np.sum(np.square(group_values) * np.asarray(weights)[:, None], axis=0))


def mask_spans(mask, times, until, min_duration=0.2, close_gap=0.12):
    mask = np.asarray(mask, bool).copy()
    t = np.asarray(times)
    u = np.asarray(until)
    if not len(mask):
        return []
    runs = np.flatnonzero(np.diff(np.r_[False, ~mask, False].astype(int)))
    for a, z in runs.reshape(-1, 2):
        if a > 0 and z < len(mask) and t[z] - u[a - 1] <= close_gap + 1e-8:
            if np.all(t[a : z + 1] <= u[a - 1 : z] + 1e-7):
                mask[a:z] = True
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return [
        [float(t[a]), float(u[z - 1])]
        for a, z in edges.reshape(-1, 2)
        if u[z - 1] - t[a] >= min_duration - 1e-8
    ]


def merge_spans(spans):
    answer = []
    for a, z in sorted(spans):
        if z <= a:
            continue
        if answer and a <= answer[-1][1] + 1e-7:
            answer[-1][1] = max(z, answer[-1][1])
        else:
            answer.append([float(a), float(z)])
    return answer


def best_peaks(cost, length, step=10, limit=5):
    indices = np.arange(0, len(cost), step)
    if not len(indices):
        return []
    coarse = cost[indices]
    minima = list(find_peaks(-coarse, distance=max(1, round(0.35 * length / step)))[0])
    minima.extend([0, len(indices) - 1])
    minima = sorted(set(minima), key=lambda i: coarse[i])
    result = []
    for i in minima:
        lo = max(0, indices[i] - step)
        hi = min(len(cost), indices[i] + step + 1)
        j = lo + int(np.argmin(cost[lo:hi]))
        if not np.isfinite(cost[j]):
            continue
        if any(abs(j - k) < 0.35 * length for k in result):
            continue
        result.append(j)
        if len(result) >= limit:
            break
    return result


def build_matches(
    features,
    exemplar,
    scales,
    bank,
    others=(),
    speed_factors=(0.9, 1.0, 1.1),
    scan_stride=0.2,
    query_evidence=None,
):
    query, qneutral = (
        query_evidence
        if query_evidence is not None
        else (positions(features, scales), neutral_distances(features, scales, bank))
    )
    ref = positions(exemplar, scales)
    rneutral = neutral_distances(exemplar, scales, bank)
    other = [positions(f, scales) for f in others]
    weights, contrast = task_weights(ref, rneutral, other)
    modes = {"uniform": np.full(6, 1 / 6), "selected": weights}
    results = {m: [] for m in modes}
    for factor in speed_factors:
        length = max(3, round(len(exemplar["times"]) * factor))
        if length > len(features["times"]):
            continue
        r = {g: resample_profile(ref[g], length) for g in GROUPS}
        rn = np.stack([resample_profile(rneutral[g][:, None], length)[:, 0] for g in GROUPS])
        errors = np.stack([sliding_rms(query[g], r[g]) for g in GROUPS])
        observed = observable_windows(features["times"], features["until"], length)
        for mode, w in modes.items():
            cost = combine(errors, w)
            cost[~observed] = np.inf
            for start in best_peaks(cost, length, step=max(1, round(scan_stride * 50))):
                stop = start + length
                local = np.stack(
                    [
                        np.sqrt(np.mean(np.square(query[g][start:stop] - r[g]), axis=1))
                        for g in GROUPS
                    ]
                )
                neutral = np.stack([qneutral[g][start:stop] for g in GROUPS])
                results[mode].append(
                    dict(
                        start_index=int(start),
                        length=int(length),
                        speed_factor=float(factor),
                        error=float(cost[start]),
                        local_error=combine(local, w).astype(np.float32),
                        neutral_error=combine(neutral, w).astype(np.float32),
                        reference_neutral_error=combine(rn, w).astype(np.float32),
                    )
                )
    return dict(
        weights=weights.tolist(),
        contrast=contrast,
        matches=results,
        reference_frames=len(exemplar["times"]),
        reference_seconds=len(exemplar["times"]) / 50.0,
    )


def detect(cache, times, until, parameters, mode="selected", refine=True):
    """Only kinematic matches and actual clocks; no annotation/event/state fields."""
    answer = []
    accepted = []
    threshold = float(parameters["distance"])
    for m in cache["matches"][mode]:
        if m["error"] > threshold:
            continue
        a = m["start_index"]
        z = a + m["length"]
        if refine:
            local = m["local_error"]
            qn = m["neutral_error"]
            rn = m["reference_neutral_error"]
            local_cut = max(0.12, threshold * float(parameters["local_factor"]))
            support = (
                (local <= local_cut)
                & (qn >= parameters["neutral_margin"])
                & (rn >= parameters["neutral_margin"])
            )

            support &= qn >= local * parameters.get("neutral_ratio", 0.7)
            spans = mask_spans(
                support,
                np.asarray(times)[a:z],
                np.asarray(until)[a:z],
                parameters.get("min_duration", 0.2),
                parameters.get("close_gap", 0.12),
            )
        else:
            spans = [[float(times[a]), float(until[z - 1])]]
        answer.extend(spans)
        if spans:
            accepted.append(
                dict(
                    error=m["error"],
                    speed_factor=m["speed_factor"],
                    coarse_span=[float(times[a]), float(until[z - 1])],
                    observed_spans=spans,
                )
            )
    return merge_spans(answer), accepted


import threading

_KINEMATICS = None

_KINEMATICS_LOCK = threading.Lock()


def frozen_kinematics():
    global _KINEMATICS
    with _KINEMATICS_LOCK:
        if _KINEMATICS is None:
            import torch

            torch.set_num_threads(1)
            from .preprocess import Kinematics

            _KINEMATICS = Kinematics()
    return _KINEMATICS


def load_features_fast(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        base = dict(times=z["times"], until=z["until"], qpos=z["qpos"])
        if "group_root" in z.files:
            return dict(base, groups={g: z["group_" + g] for g in GROUPS})

    from .preprocess import measured_trace

    trace = measured_trace(
        base["times"],
        base["until"],
        base["qpos"],
        "reference",
        float(base["until"][-1]),
        provenance=dict(kind="GT", layout="qpos_xyz_wxyz_joints"),
    )
    return frozen_kinematics().features(trace)


def write_cache(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    meta = {k: v for k, v in result.items() if k != "matches"}
    meta["matches"] = {}
    for mode, items in result["matches"].items():
        meta["matches"][mode] = []
        for i, item in enumerate(items):
            d = {}
            for key, value in item.items():
                if isinstance(value, np.ndarray):
                    name = mode + "_" + str(i) + "_" + key
                    arrays[name] = value
                    d[key] = dict(array=name)
                else:
                    d[key] = value
            meta["matches"][mode].append(d)
    arrays["metadata"] = json.dumps(meta)
    tmp = path.with_name(path.name + ".partial.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def read_cache(path):
    import io

    with np.load(io.BytesIO(Path(path).read_bytes()), allow_pickle=False) as z:
        d = json.loads(str(z["metadata"]))
        for mode, items in d["matches"].items():
            for item in items:
                for key, value in list(item.items()):
                    if isinstance(value, dict) and "array" in value:
                        item[key] = z[value["array"]]
    return d
