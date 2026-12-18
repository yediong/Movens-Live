from __future__ import annotations
import numpy as np


def inplace_future_progress(frame_id: int, total_frames: int, horizon: int = 30):
    if total_frames <= 0 or frame_id < 0:
        raise ValueError("Invalid motion progress timeline")
    p = np.minimum(np.arange(frame_id + 1, frame_id + horizon + 1), total_frames - 1) / max(
        total_frames - 1, 1
    )
    return np.stack((p, 1 - p, p, np.sin(2 * np.pi * p), np.cos(2 * np.pi * p)), -1).astype(
        np.float32
    )


class ReplyDebounce:
    def __init__(self, consecutive=2):
        if consecutive < 1:
            raise ValueError("Positive debounce count required")
        self.consecutive, self.streak = (consecutive, 0)

    def update(self, probability):
        self.streak = self.streak + 1 if probability >= 0.5 else 0
        return self.streak == self.consecutive


def body_metrics(prediction, target, *, fps=50):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Frame rate must be positive and finite")
    p, g = (np.asarray(prediction, np.float64), np.asarray(target, np.float64))
    if p.shape != g.shape:
        raise ValueError("Predicted and reference trajectories must have the same shape")
    if p.ndim != 2 or len(p) < 3 or p.shape[1] != 36:
        raise ValueError("Body metrics require >=3 physical 36D frames")
    if not (np.isfinite(p).all() and np.isfinite(g).all()):
        raise ValueError("Non-finite closed-loop motion")

    def rms(x):
        return float(np.sqrt(np.mean(x**2)))

    pq, gq = (p[:, 32:36], g[:, 32:36])
    pn, gn = (np.linalg.norm(pq, axis=-1), np.linalg.norm(gq, axis=-1))
    if (pn < 1e-08).any() or (gn < 1e-08).any():
        raise ValueError("Zero root quaternion")
    dot = np.clip(np.abs(np.sum(pq * gq, -1) / (pn * gn)), 0, 1)
    return dict(
        joint_rmse_rad=rms(p[:, :29] - g[:, :29]),
        root_xy_rmse_m=rms(p[:, 29:31] - g[:, 29:31]),
        root_z_rmse_m=rms(p[:, 31] - g[:, 31]),
        root_rotation_deg=float(np.mean(np.degrees(2 * np.arccos(dot)))),
        joint_velocity_error_rad_s=rms(np.diff(p[:, :29] - g[:, :29], axis=0) * fps),
        joint_acceleration_error_rad_s2=rms(np.diff(p[:, :29] - g[:, :29], n=2, axis=0) * fps**2),
    )
