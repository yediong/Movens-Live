import numpy as np

from scipy.spatial import cKDTree


def feature_one(s, out, bank):
    path = out / "features_canonical" / (s["id"] + ".npz")
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    with np.load(s["reference_features"]) as z:
        q = z["qpos"].astype(float)
        t = z["times"].astype(float)
    if q.shape[1] != 36 or len(t) != len(q):
        raise ValueError("Native qpos/clock mismatch")
    distances = cKDTree(bank).query(q[:, 7:], workers=1)[0] / np.sqrt(29)
    dt = np.diff(t)
    speed = np.zeros(len(t))
    angular = np.zeros(len(t))
    valid = np.ones(len(t), dtype=bool)
    valid[1:] = np.isclose(dt, 0.02, atol=1e-5)
    valid[:-1] &= valid[1:]
    speed[1:] = np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1) / np.maximum(dt, 1e-9)
    quat = q[:, 3:7]
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    angular[1:] = (
        2
        * np.arccos(np.clip(np.abs(np.sum(quat[1:] * quat[:-1], axis=1)), 0, 1))
        / np.maximum(dt, 1e-9)
    )
    data = dict(times=t, distance=distances, speed=speed, angular=angular, valid=valid)
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, **data)
    return data


def guard(pred, feature, tau, hold=0.4, lookahead=0.6, speed_limit=0.12, approach=False):
    """Only veto a continuous listen-like prefix. Never read GT/control/task times."""
    t = feature["times"]
    mask = (feature["distance"] <= tau) & feature["valid"]
    if speed_limit is not None:
        mask &= (feature["speed"] <= speed_limit) & (feature["angular"] <= 0.5)
    answer = []
    evidence = []
    for start, end in pred:
        i = int(np.searchsorted(t, start))
        stop = int(np.searchsorted(t, end))
        limit = min(stop, len(t))
        seek = min(limit, int(np.searchsorted(t, start + lookahead)) + 1)
        found = None
        j = i
        while j < seek:
            if not mask[j]:
                j += 1
                continue
            k = j + 1
            while k < limit and mask[k]:
                k += 1
            duration = (t[k - 1] + 0.02) - t[j]
            if duration + 1e-9 >= hold:
                if approach and j > i:
                    path = feature["distance"][i : j + 1]
                    toward = np.mean(np.diff(path) <= 0.003) >= 0.9 and path[-1] <= max(
                        tau, 0.5 * path[0]
                    )
                    calm = speed_limit is None or np.max(feature["speed"][i : j + 1]) <= speed_limit
                    if not (toward and calm):
                        j = k
                        continue
                found = (j, k)
                break
            j = k
        if found is None:
            answer.append([start, end])
            continue
        j, k = found
        new_start = min(end, float(t[k - 1] + 0.02))
        if new_start < end - 1e-8:
            answer.append([max(start, new_start), end])
        evidence.append(
            dict(
                original_start=start,
                new_start=new_start,
                listen_evidence=[float(t[j]), float(t[k - 1] + 0.02)],
                reason="continuous_observed_listen_pose",
                all_interval_rejected=new_start >= end - 1e-8,
            )
        )
    return answer, evidence
