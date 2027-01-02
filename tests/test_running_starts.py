"""Tilted floors (``floor_tilt``), hard landings of feet and hands, and starts out of a running policy (``entry_states``)."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_habits import STEP, UPRIGHT, state
from test_mujoco import pytestmark  # noqa: F401  the K1 model is needed
import torch


def turned(angle):
    c, s = np.cos(angle), np.sin(angle)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float32)


def test_tilt():
    from mimicnow.config import build_parser, parse_args
    from mimicnow.mdp import XI_DIM, XI_TILT, context_in_heading, gravity_frame

    xi = torch.zeros(2, XI_DIM)
    assert torch.equal(gravity_frame(xi), torch.eye(3).expand(2, 3, 3))  # level: nothing changes
    xi[1, XI_TILT] = np.sin(np.radians(6))
    G = gravity_frame(xi)[1]
    assert torch.allclose(G @ G.T, torch.eye(3), atol=1e-6)
    down = G @ torch.tensor([0.0, 0.0, -1.0])
    assert down.tolist() == pytest.approx([np.sin(np.radians(6)), 0, -np.cos(np.radians(6))], abs=1e-6)
    S = state(R=turned(np.pi / 2)[None])  # the robot looks along y: a slope down along x goes down to its right
    assert context_in_heading(S, xi[1:])[0, XI_TILT:].tolist() == pytest.approx([0, -np.sin(np.radians(6))], abs=1e-6)
    assert build_parser().get_default("floor_tilt") == 0
    with pytest.raises(SystemExit):
        parse_args(["--floor_tilt", "30"])


def test_feet_and_hands():
    from mimicnow.impact import FeetImpact, HandImpact
    from mimicnow.kinematics import RobotKinematics

    kin = RobotKinematics("cpu")
    for cost, free in ((FeetImpact(kin, "cpu"), 1.2), (HandImpact(kin, "cpu"), 0.8)):
        assert len(set(cost.parts)) == 2  # left and right
        P, B = kin.forward(*state(), all_bodies=True)[:2]
        lowest = (P[0, cost.body] + (B[0, cost.body] @ cost.at.unsqueeze(-1)).squeeze(-1))[:, 2].min().item()
        on_the_floor = 1.0 - lowest
        assert cost(state(height=on_the_floor, speed=free)).item() == pytest.approx(0, abs=1e-6)
        assert cost(state(height=on_the_floor, speed=free + 1)).item() == pytest.approx(STEP, rel=0.02)
        assert cost(state(height=on_the_floor + 0.5, speed=free + 1)).item() < 1e-6  # far from the floor


def test_entries(tmp_path):
    from mimicnow.robot import JOINT_NAMES
    from mimicnow.running_starts import RunningStarts

    n, back = len(JOINT_NAMES), list(reversed(JOINT_NAMES))  # another joint order than the training's
    q = np.arange(n, dtype=np.float32)[None] / 100
    np.savez(tmp_path / "s.npz", joints=np.array(back), z=[0.7], R=UPRIGHT.numpy(), v=[[2.0, 0, 0]], w=[[0, 0, 0]], q=q, qd=q, target=q)
    ref = lambda f: (torch.tensor([[3.0, 4.0, 0.9]]).repeat(len(f), 1), turned(np.pi / 2).repeat(len(f), 1, 1))  # noqa: E731
    motion = SimpleNamespace(names=["roll", "roll_entry"], clip_start=torch.tensor([0, 50]), ref_state=ref)
    make = lambda share: RunningStarts(tmp_path / "s.npz", motion, torch.zeros(n), 0.5, share, "cpu")  # noqa: E731
    frames = torch.tensor([7, 8, 9])
    use, chosen = make(1.0).choose(torch.tensor([True, False, True]), frames)
    assert use.tolist() == [True, False, True] and chosen.tolist() == [50, 8, 50]
    assert not make(0.0).choose(torch.ones(3, dtype=torch.bool), frames)[0].any()
    p, R, v, _, joints, _, command = make(1.0).states(frames)
    assert p[0].tolist() == pytest.approx([3, 4, 0.7])  # the clip's place, the runner's height
    assert torch.allclose(R[0], turned(np.pi / 2), atol=1e-6) and v[0].tolist() == pytest.approx([0, 2, 0], abs=1e-6)  # the clip's heading
    assert joints[0].tolist() == pytest.approx(q[0, ::-1].tolist()) and torch.allclose(command, joints / 0.5)
    motion.names = ["roll", "walk"]
    with pytest.raises(ValueError, match="_entry"):
        make(1.0)
