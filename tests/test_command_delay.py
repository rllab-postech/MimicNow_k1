"""Commands that reach the motors late (``command_delay_ms``): the same rule in the simulator and in the world model."""

import pytest
from test_mujoco import pytestmark  # noqa: F401  the K1 model is needed
import torch


def test_late_action():
    from mimicnow.mdp import NUM_J, XI_COM, XI_DIM, XI_LATE, XI_TILT, late_action, normalize_xi

    xi = torch.zeros(3, XI_DIM)
    xi[:, XI_LATE] = torch.tensor([0.0, 0.5, 1.0])  # 0, 10 and 20 ms
    before, now = torch.full((3, NUM_J), 2.0), torch.full((3, NUM_J), 4.0)
    assert late_action(now, before, xi)[:, 0].tolist() == [4.0, 3.0, 2.0]
    assert torch.equal(late_action(now, torch.zeros_like(before), xi), now)  # an episode's first command
    assert torch.equal(late_action(now, before, torch.zeros_like(xi)), now)  # off: nothing changes
    assert XI_LATE == XI_COM + 3 == XI_TILT - 1 == XI_DIM - 3 and normalize_xi(xi).shape == xi.shape


def test_setting():
    from mimicnow.config import build_parser, parse_args

    assert build_parser().get_default("command_delay_ms") == 0
    assert parse_args(["--command_delay_ms", "20"]).command_delay_ms == 20
    with pytest.raises(SystemExit):
        parse_args(["--command_delay_ms", "30"])
