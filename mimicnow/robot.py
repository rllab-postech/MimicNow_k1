"""The K1's articulation, following BeyondMimic's actuator model.

``MIMICNOW_ROBOT`` (k1, the default, or k1_guard for a K1 with added parts) selects the model; it is read once, at import.
scripts/train.py --config sets it from the config's ``robot`` and scripts/evaluate.py from the checkpoint. The K1's values live in
robot_k1.py; another robot needs a file like it.

Joint drives are implicit PD with a 10 Hz natural frequency and damping ratio 2 on the reflected motor armature, and
the action scale is 0.25 * effort_limit / stiffness, as in BeyondMimic. The robot's bodies collide with each other
(self-collisions) and with the ground.
"""

from __future__ import annotations

import importlib
import os
import re
import sys

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

ROBOT = os.environ.get("MIMICNOW_ROBOT", "k1")
if ROBOT not in ("k1", "k1_guard"):
    raise ValueError(f"MIMICNOW_ROBOT must be k1 or k1_guard, not {ROBOT!r} (the Unitree G1 is in the original: https://github.com/wangyenjen/MimicNow)")
_spec = importlib.import_module(f".robot_{ROBOT}", __package__)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DESCRIPTION_DIR = os.path.join(DATA_DIR, _spec.DESCRIPTION)  # MJCF, gap networks, collision pairs
MJCF_PATH = os.path.join(DATA_DIR, _spec.MJCF)
USD_PATH = os.path.join(DATA_DIR, _spec.USD)
if ROBOT == "k1_guard" and not os.path.exists(MJCF_PATH) and not any(a.startswith("--model") for a in sys.argv):
    raise FileNotFoundError("The model of a K1 with added parts is not in this repository: make it with tools/prepare_k1.py --model (tools/mocap/README.md)")
JOINT_NAMES = _spec.JOINT_NAMES
TRACKED_BODIES = _spec.TRACKED_BODIES
JOINT_MOTORS = _spec.JOINT_MOTORS
DEFAULT_JOINT_POS = _spec.DEFAULT_JOINT_POS
NUM_JOINTS = len(JOINT_NAMES)

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10 Hz
DAMPING_RATIO = 2.0


def _kp(arm):
    return arm * NATURAL_FREQ**2


def _kd(arm):
    return 2.0 * DAMPING_RATIO * arm * NATURAL_FREQ


def motor_of(joint_name: str) -> tuple[float, float, float]:
    key = joint_name.replace("left_", "").replace("right_", "").replace("_joint", "")
    return JOINT_MOTORS[key]


def action_scale(joint_name: str) -> float:
    effort, _, arm = motor_of(joint_name)
    return 0.25 * effort / _kp(arm)


def default_joint_pos_list() -> list[float]:
    out = []
    for name in JOINT_NAMES:
        val = 0.0
        for pat, v in DEFAULT_JOINT_POS.items():
            if re.fullmatch(pat, name):
                val = v
        out.append(val)
    return out


def _actuators() -> dict[str, ImplicitActuatorCfg]:
    acts = {}
    for name in JOINT_NAMES:
        effort, vel, arm = motor_of(name)
        acts[name.replace("_joint", "")] = ImplicitActuatorCfg(
            joint_names_expr=[name],
            effort_limit_sim=effort,
            velocity_limit_sim=vel,
            stiffness=_kp(arm),
            damping=_kd(arm),
            armature=arm,
        )
    return acts


ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        variants={"Physics": "mujoco"},
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, linear_damping=0.0, angular_damping=0.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, _spec.INIT_HEIGHT), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0}),
    soft_joint_pos_limit_factor=0.9,
    actuators=_actuators(),
)
