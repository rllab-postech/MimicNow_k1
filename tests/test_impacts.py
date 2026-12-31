"""How hard the K1 hits the floor: the cost in training (mimicnow/impact.py) and the test in MuJoCo (scripts/measure_impacts.py)."""

import sys

from conftest import STUBS, run
import pytest
from test_mujoco import pytestmark  # noqa: F401  the K1 model is needed
import torch

sys.path[:0] = STUBS


def test_cost_of_coming_down():
    from mimicnow.impact import FloorImpact
    from mimicnow.kinematics import RobotKinematics

    kin = RobotKinematics("cpu")
    impact = FloorImpact(kin, "cpu")
    assert "pelvis" in impact.parts and not any("knee" in p or "wrist" in p for p in impact.parts)
    on_its_back = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])

    def cost(height, speed):
        still = torch.zeros(1, 3)
        state = torch.tensor([[0.0, 0.0, height]]), on_its_back[None], torch.tensor([[0.0, 0.0, -speed]]), still
        return impact((*state, torch.zeros(1, len(kin.q_lo)), torch.zeros(1, len(kin.q_lo)))).item()

    assert cost(0.05, 2.5) == pytest.approx(2.0 * 0.02, rel=0.02)  # on the floor and 2 m/s too fast, for a control step of 20 ms
    assert cost(0.05, 0.4) == 0  # slow enough
    assert cost(1.0, 2.5) < 1e-6  # still in the air


def test_policy_and_falls(bundle):
    out = run("scripts/measure_impacts.py", bundle / "mimic/rllab_dance", "--robots", 1, "--processes", 6)
    assert out.count("0 of 6 robots fell") == 2 and "left_ankle_roll_link" in out
    fall = run("scripts/measure_impacts.py", "--falls", 12, "--processes", 4)
    assert "12 falls" in fall and "hip_pitch_link" in fall
    run("scripts/measure_impacts.py", code=2)  # neither a policy nor falls
