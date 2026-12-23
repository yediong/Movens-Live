"""Validate and interpolate full G1 pose sequences."""

import numpy as np


def validate_qpos(qpos):
    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != 36 or not len(qpos) or not np.isfinite(qpos).all():
        raise ValueError("Expected nonempty finite G1 qpos [T,36]")
    if not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1e-4):
        raise ValueError("G1 quaternion must be unit wxyz")
    return qpos


def resample_qpos(qpos, source_fps, times):
    """Timestamp interpolation only, no DTW, root fitting, clipping or padding."""
    from scipy.spatial.transform import Rotation, Slerp

    qpos = validate_qpos(qpos)
    if not np.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("Invalid G1 FPS")
    source_times = np.arange(len(qpos)) / source_fps
    times = np.asarray(times, dtype=np.float64)
    if (
        len(source_times) < 2
        or not len(times)
        or times[0] < 0
        or times[-1] > source_times[-1] + 1e-8
    ):
        raise ValueError("G1 reference does not cover all requested timestamps")
    query = np.minimum(times, source_times[-1])
    out = np.stack([np.interp(query, source_times, qpos[:, i]) for i in range(36)], axis=1)
    rotation = Slerp(source_times, Rotation.from_quat(qpos[:, [4, 5, 6, 3]]))(query)
    out[:, 3:7] = rotation.as_quat()[:, [3, 0, 1, 2]]
    return validate_qpos(out)
