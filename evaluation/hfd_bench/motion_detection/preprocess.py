from dataclasses import dataclass

from pathlib import Path

import json

import numpy as np

from scipy.spatial.transform import Rotation

FEATURE_SCHEMA = "g1_heading_local_motion_body_gravity_v1"


def check_poses(q):
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite motion sample")
    norm = np.linalg.norm(q[:, 3:7], axis=1)
    if np.any(abs(norm - 1) > 1e-3):
        raise ValueError("Invalid wxyz quaternion norm")
    q = q.copy()
    q[:, 3:7] /= norm[:, None]
    return q


@dataclass
class Trace:
    times: np.ndarray
    until: np.ndarray
    qpos: np.ndarray
    source: str
    horizon: float
    issues: list
    provenance: dict

    def gaps(self):
        gaps = []
        last = 0.0
        for a, b in zip(self.times, self.until):
            if a > last + 1e-8:
                gaps.append([float(last), float(a)])
            last = max(last, float(b))
        if self.horizon > last + 1e-8:
            gaps.append([last, float(self.horizon)])
        return gaps

    def observed(self, a, b):
        lo = int(np.searchsorted(self.times, a, side="left"))
        hi = int(np.searchsorted(self.times, b, side="right"))
        return slice(lo, hi)

    def fully_observed(self, a, b):
        return b > a and not any(lo < b - 1e-8 and hi > a + 1e-8 for lo, hi in self.gaps())


def measured_trace(times, until, qpos, source, horizon, issues=None, provenance=None):
    if source not in ("reference", "executed"):
        raise ValueError("Separate reference and executed clocks")
    q = check_poses(qpos)
    times = np.asarray(times, float)
    until = np.asarray(until, float)
    if len(q) != len(times) or len(until) != len(times):
        raise ValueError("Timestamp/frame count differs")
    if not np.isfinite(times).all() or not np.isfinite(until).all() or np.any(until <= times):
        raise ValueError("Invalid sample validity interval")
    order = np.argsort(times, kind="stable")
    times = times[order]
    until = until[order]
    q = q[order]
    keep = np.ones(len(q), bool)
    issues = list(issues or [])

    for i in range(1, len(q)):
        if times[i] < until[i - 1] - 1e-8:
            if times[i] == times[i - 1] and np.allclose(q[i], q[i - 1], atol=1e-9, rtol=0):
                keep[i - 1] = False
                issues.append(dict(kind="duplicate_identical_sample", time=float(times[i])))
            else:
                raise ValueError(
                    "Overlapping or conflicting published samples require an explicit executed/overwrite clock"
                )
    return Trace(
        times[keep], until[keep], q[keep], source, float(horizon), issues, provenance or {}
    )


class Kinematics:
    def __init__(self):
        import hashlib
        from omg.robots.g1.kinematics import G1Kinematics
        from joints import NATIVE_JOINT_NAMES

        self.model = (
            G1Kinematics(
                str(
                    Path(__file__).resolve().parents[2]
                    / "motion/vendor/OMG/assets/robots/g1/g1_kinematics.json"
                )
            )
            .cpu()
            .eval()
        )
        self.spec = json.loads(Path(self.model.kinematics_path).read_text())
        self.joints = list(self.model.joint_order)
        self.bodies = self.model.body_name_to_index
        assert self.joints == list(NATIVE_JOINT_NAMES)
        self.limits = np.stack(
            (self.model.joint_lower_limits.numpy(), self.model.joint_upper_limits.numpy()), axis=1
        )
        self.fingerprint = hashlib.sha256(Path(self.model.kinematics_path).read_bytes()).hexdigest()

    def fk(self, q):
        import torch

        blocks = []
        with torch.inference_mode():
            for i in range(0, len(q), 256):
                blocks.append(
                    self.model.forward_kinematics(
                        torch.as_tensor(q[i : i + 256], dtype=torch.float32)
                    )["body_pos_w"].numpy()
                )
        return np.concatenate(blocks)

    def features(self, trace):
        q = trace.qpos
        t = trace.times
        body = self.fk(q)
        rot = Rotation.from_quat(q[:, [4, 5, 6, 3]])
        yaw = np.arctan2(rot.as_matrix()[:, 1, 0], rot.as_matrix()[:, 0, 0])
        heading = Rotation.from_euler("z", yaw.reshape(-1, 1))
        local = np.einsum(
            "tij,tbj->tbi", heading.as_matrix().transpose(0, 2, 1), body - q[:, None, :3]
        )
        dt = np.diff(t)
        valid = np.r_[False, (dt > 1e-9) & (trace.until[:-1] >= t[1:] - 1e-8)]
        vel = np.zeros((len(q), 3))
        ang = np.zeros_like(vel)
        jv = np.zeros((len(q), 29))
        bv = np.zeros_like(local)
        safe = np.maximum(dt, 1e-9)
        vel[1:] = heading[:-1].inv().apply(np.diff(q[:, :3], axis=0) / safe[:, None])
        ang[1:] = (rot[:-1].inv() * rot[1:]).as_rotvec() / safe[:, None]

        delta = np.diff(q[:, 7:], axis=0)
        continuous = ~np.isfinite(self.limits).all(axis=1)
        delta[:, continuous] = (delta[:, continuous] + np.pi) % (2 * np.pi) - np.pi
        jv[1:] = delta / safe[:, None]
        bv[1:] = np.diff(local, axis=0) / safe[:, None, None]

        up = rot.as_matrix()[:, 2, :]
        out = {"root": np.column_stack((q[:, 2], vel, ang, up))}
        mapping = {
            "torso": ("waist", "torso_link"),
            "left_arm": ("left_shoulder", "left_wrist_yaw_link"),
            "right_arm": ("right_shoulder", "right_wrist_yaw_link"),
            "left_leg": ("left_hip", "left_ankle_roll_link"),
            "right_leg": ("right_hip", "right_ankle_roll_link"),
        }
        for group, (prefix, endbody) in mapping.items():
            if group == "torso":
                ix = [i for i, n in enumerate(self.joints) if n.startswith("waist")]
            else:
                side = prefix.split("_")[0]
                terms = (
                    ("shoulder", "elbow", "wrist") if "arm" in group else ("hip", "knee", "ankle")
                )
                ix = [
                    i
                    for i, n in enumerate(self.joints)
                    if n.startswith(side + "_") and any(k in n for k in terms)
                ]
            b = self.bodies[endbody]
            out[group] = np.column_stack(
                (q[:, 7 + np.asarray(ix)], jv[:, ix], local[:, b], bv[:, b])
            )
        return dict(
            times=t,
            until=trace.until,
            qpos=q,
            valid=valid,
            groups=out,
            heading=yaw,
            feature_schema=FEATURE_SCHEMA,
            root_positions=q[:, :3],
            body_positions=body,
            source=trace.source,
            gaps=trace.gaps(),
            provenance=trace.provenance,
            fk_sha256=self.fingerprint,
        )


def save_features(path, features):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        k: features[k]
        for k in ("times", "until", "qpos", "valid", "heading", "root_positions", "body_positions")
    }
    arrays.update({"group_" + g: x for g, x in features["groups"].items()})
    arrays["metadata"] = np.array(
        json.dumps(
            {
                k: features.get(k)
                for k in ("source", "gaps", "provenance", "fk_sha256", "feature_schema")
            }
        )
    )
    np.savez_compressed(path, **arrays)
