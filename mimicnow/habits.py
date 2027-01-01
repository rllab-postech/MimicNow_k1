"""Costs against two habits of a policy that the tracking reward hardly sees: asking the motors for more torque than they have
(``reward_torque``) and a crooked posture where the reference is symmetric (``reward_symmetry``). Imagination only, the evaluation does
not count them."""

import torch

from .motion import CONTROL_DT
from .robot import JOINT_NAMES, _kd, _kp, action_scale, default_joint_pos_list, motor_of
from .symmetry import JOINT_PERM, JOINT_SIGN


class TorqueDemand:
    """How far the commands are beyond what the motors can do. The motors stop at their limit, so the motion looks the same, but they get hot."""

    def __init__(self, device, share=0.9):
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        motors = [motor_of(n) for n in JOINT_NAMES]
        self.kp, self.kd = t([_kp(m[2]) for m in motors]), t([_kd(m[2]) for m in motors])
        self.limit, self.scale = t([m[0] for m in motors]), t([action_scale(n) for n in JOINT_NAMES])
        self.default_q, self.share = t(default_joint_pos_list()), share

    def __call__(self, S, a):
        """Torque that the joint drives ask for at the end of a step, as a share of the limit, above ``share``; summed over the joints."""
        want = self.kp * (self.default_q + self.scale * a - S[4]) - self.kd * S[5]
        return torch.relu(want.abs() / self.limit - self.share).sum(-1) * CONTROL_DT


class Asymmetry:
    """How far legs and waist are from their own mirror image, and how far the pelvis leans to a side, in the frames where the reference does
    neither: every joint within ``limit`` [rad] of its mirror image."""

    def __init__(self, motion, device, limit=0.05):
        self.perm, self.sign = torch.tensor(JOINT_PERM, device=device), torch.tensor(JOINT_SIGN, dtype=torch.float32, device=device)
        self.lower = torch.tensor([float(any(k in n for k in ("hip", "knee", "waist"))) for n in JOINT_NAMES], device=device)
        off, lean = self.off(motion.q.float()).abs().amax(-1), motion.root_R.float()[:, 2, 1].abs()
        self.frames = ((off < limit) & (lean < limit)).float()

    def off(self, q):
        return q - q[..., self.perm] * self.sign

    def __call__(self, S, f):
        """Squared angles [rad^2]."""
        cost = (self.off(S[4]).square() * self.lower).sum(-1) / 2 + 4 * S[1][..., 2, 1].square()
        return cost * self.frames[f] * CONTROL_DT
