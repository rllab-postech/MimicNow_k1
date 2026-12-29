"""ROBOTIS AI Sapiens K1 Rev.3 (23 DoF): description from ROBOTIS-GIT/ai_sapiens (tools/prepare_k1.py), motor
constants, default pose and tracked bodies from ROBOTIS-GIT/cyclo_lab (K1_REV1_INERTIA_TUNED_CFG, SuperMimic task)."""

import math

DESCRIPTION = "k1_description"
MJCF = "k1_description/mjcf/k1.xml"
USD = "k1_usd/k1/k1.usda"
INIT_HEIGHT = 0.8

# Joint order of the reference motions and the policy (MJCF tree order).
_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")
JOINT_NAMES = [
    *(f"left_{j}_joint" for j in _LEG), *(f"right_{j}_joint" for j in _LEG), "waist_yaw_joint",
    *(f"left_{j}_joint" for j in _ARM), *(f"right_{j}_joint" for j in _ARM),
]  # fmt: skip

# The anchor/root is the pelvis.
TRACKED_BODIES = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_rubber_hand",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_rubber_hand",
]  # fmt: skip

# Per-joint (effort limit, velocity limit, armature) by motor type.
_QC060 = (47.277, 200.0 * 2.0 * math.pi / 60.0, 0.00564892)
_QC080 = (96.864, 110.0 * 2.0 * math.pi / 60.0, 0.01936542)
JOINT_MOTORS = {
    "hip_pitch": _QC080, "hip_roll": _QC080, "hip_yaw": _QC080, "knee": _QC080,
    "ankle_pitch": _QC080, "ankle_roll": _QC060, "waist_yaw": _QC080,
    "shoulder_pitch": _QC060, "shoulder_roll": _QC060, "shoulder_yaw": _QC060, "elbow": _QC060, "wrist_roll": _QC060,
}  # fmt: skip

DEFAULT_JOINT_POS = {
    ".*_hip_pitch_joint": -0.18,
    ".*_knee_joint": 0.36,
    ".*_ankle_pitch_joint": -0.18,
    ".*_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.25,
    "right_shoulder_roll_joint": -0.25,
    ".*_elbow_joint": 0.95,
    "left_wrist_roll_joint": 0.15,
    "right_wrist_roll_joint": -0.15,
}
