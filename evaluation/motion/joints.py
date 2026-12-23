"""Named HFD/IsaacLab -> native G1 joint-order conversion.

Source contract: HFD scripts/deploy/run_sonic_sim_record_online.py writes
state[:29] = mujoco_joints[[0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,
                          16,23,5,11,17,24,18,25,19,26,20,27,21,28]].
Root xyz and quaternion wxyz are identical in both formats.
"""

import numpy as np

NATIVE_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
HFD_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)
HFD_TO_NATIVE = [HFD_JOINT_NAMES.index(name) for name in NATIVE_JOINT_NAMES]
TEXTOP_QPOS_JOINTS = list(range(19)) + list(range(22, 26))
TEXTOP_JOINT_NAMES = [NATIVE_JOINT_NAMES[i] for i in TEXTOP_QPOS_JOINTS]
TEXTOP_HFD_JOINTS = [HFD_JOINT_NAMES.index(name) for name in TEXTOP_JOINT_NAMES]


def hfd_motion_to_qpos(raw):
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[1] != 36:
        raise ValueError("HFD motion must have shape (T,36)")
    return np.concatenate((raw[:, 29:36], raw[:, :29][:, HFD_TO_NATIVE]), axis=1)
