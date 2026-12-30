"""The K1 of robot_k1.py with parts added to its links, for example a guard for rolling. The model itself is not in this repository.

The joints, motors and tracked bodies are the K1's, so its policies and the robot's software fit both. The files are made by
`MIMICNOW_ROBOT=k1_guard .venv/bin/python tools/prepare_k1.py --model DESCRIPTION/mujoco/NAME/k1.xml --motions ...`."""

from .robot_k1 import DEFAULT_JOINT_POS, INIT_HEIGHT, JOINT_MOTORS, JOINT_NAMES, TRACKED_BODIES  # noqa: F401

DESCRIPTION = "k1_guard_description"
MJCF = "k1_guard_description/mjcf/k1.xml"
USD = "k1_guard_usd/k1/k1.usda"
