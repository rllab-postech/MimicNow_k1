"""Costs against too much torque, a crooked posture and a guard that hits the floor; continuing from a trained policy."""

import sys
from types import SimpleNamespace

from conftest import ROOT, STUBS
import pytest
from test_mujoco import pytestmark  # noqa: F401  the K1 model is needed
import torch

sys.path[:0] = STUBS
UPRIGHT = torch.eye(3)[None]
STILL = torch.zeros(1, 3)
STEP = 0.02  # costs are per control step [s]


def state(q=None, height=1.0, speed=0.0, R=UPRIGHT):
    from mimicnow.robot import default_joint_pos_list

    q = torch.tensor(default_joint_pos_list()) if q is None else q
    return torch.tensor([[0.0, 0.0, height]]), R, torch.tensor([[0.0, 0.0, -speed]]), STILL, q[None], torch.zeros(1, len(q))


def test_torque():
    from mimicnow.habits import TorqueDemand
    from mimicnow.robot import JOINT_NAMES

    torque, a = TorqueDemand("cpu"), torch.zeros(1, len(JOINT_NAMES))
    assert torque(state(), a).item() == 0
    a[0, 3] = 2.0  # an action of 1 asks for a quarter of the limit
    assert torque(state(), a).item() == 0
    a[0, 3] = -8.0  # twice the limit
    assert torque(state(), a).item() == pytest.approx((2 - 0.9) * STEP, rel=1e-4)


def test_symmetry():
    from mimicnow.habits import Asymmetry
    from mimicnow.robot import JOINT_NAMES

    i, k = (JOINT_NAMES.index(f"{side}_hip_yaw_joint") for side in ("left", "right"))
    straight, crooked = torch.zeros(len(JOINT_NAMES)), torch.zeros(len(JOINT_NAMES))
    crooked[i] = 0.3
    turned_out = crooked.clone()
    turned_out[k] = -0.3  # both feet point outwards: that is symmetric
    motion = SimpleNamespace(q=torch.stack((straight, turned_out, crooked)), root_R=UPRIGHT.repeat(3, 1, 1))
    asymmetry = Asymmetry(motion, "cpu")
    assert asymmetry.frames.tolist() == [1, 1, 0]
    cost = lambda q, frame: asymmetry(state(q), torch.tensor([frame])).item()  # noqa: E731
    assert cost(straight, 0) == cost(turned_out, 0) == 0
    assert cost(crooked, 0) == pytest.approx(0.3**2 * STEP, rel=1e-4)
    assert cost(crooked, 2) == 0  # the reference is crooked itself


def test_guard(tmp_path, monkeypatch):
    import mujoco

    from mimicnow import impact
    from mimicnow.kinematics import RobotKinematics

    kin = RobotKinematics("cpu")
    with pytest.raises(ValueError, match="guard_"):
        impact.GuardImpact(kin, "cpu")
    spec = mujoco.MjSpec.from_file(impact.MJCF_PATH)
    shape = dict(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.02, 0.05, 0], pos=[-0.3, 0, 0], contype=1, conaffinity=1)
    spec.body("pelvis").add_geom(name="guard_seat", **shape)
    spec.meshdir = str((ROOT / impact.MJCF_PATH).parent / spec.meshdir)
    spec.compile()
    (tmp_path / "k1.xml").write_text(spec.to_xml())
    monkeypatch.setattr(impact, "MJCF_PATH", str(tmp_path / "k1.xml"))
    guard, body = impact.GuardImpact(kin, "cpu"), impact.FloorImpact(kin, "cpu")
    assert guard.parts == ["guard_seat"]
    on_its_back = torch.tensor([[[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]])  # the guard, 30 cm behind the pelvis, points down
    landing = state(height=0.32, speed=1.5, R=on_its_back)
    assert guard(landing).item() == pytest.approx(1.0 * STEP, rel=0.06)  # its surface is on the floor, 1 m/s too fast
    assert body(landing).item() < 1e-4  # the pelvis behind it is still high up


def test_continue(tmp_path):
    import yaml

    import k1
    from mimicnow.config import build_parser, parse_args

    assert build_parser().get_default("init_policy") == "" and not any(
        build_parser().get_default(k) for k in ("reward_torque", "reward_symmetry", "reward_impact_guard", "critic_only_iters")
    )
    checkpoint = ROOT / "checkpoints/k1_dance.pt"
    config = yaml.safe_load(k1.Motion("dance").run_config(tmp_path / "k1_dance", False, checkpoint).read_text())
    assert config["init_policy"] == str(checkpoint) and config["critic_only_iters"] == 300 and config["policy_lr"] == 1.5e-4
    args = parse_args(["--init_policy", config["init_policy"], "--critic_only_iters", "300", "--reward_torque", "4"])
    assert args.init_policy == str(checkpoint) and args.reward_torque == 4
    assert "init_policy" not in k1.Motion("dance").run_config(tmp_path / "k1_dance-2", False).read_text()
