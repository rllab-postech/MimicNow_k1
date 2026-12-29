"""Learned odometer: the robot's horizontal position from its own sensors, without external tracking.

A policy with ``root_feedback`` observes the horizontal offset to the reference, which a real robot does not know. The
odometer estimates how far the pelvis moves between two observations and sums it up from a known start. It reads
only what the policy observes anyway (joint encoders, gyro, gravity direction, last action, orientation relative to the
reference). Two parts:

* An orientation filter (gyro, corrected by the measured orientation with gain ``KAPPA``).
* Leg kinematics: if a point of a sole does not move on the floor, the pelvis moves by the opposite of that point's motion
  seen from the pelvis. A network weighs the ten sole points (softmax) and adds a small correction, which covers
  sliding, rolling and flight.

The idea is from the notes of XMimic (T22-T26); its code is not public and this is an independent implementation.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import nn

from .mdp import NUM_J, ROOT_FEEDBACK
from .motion import CONTROL_DT
from .robot import MJCF_PATH
from .rotations import so3_exp, so3_log

HIST = 4  # observations the network sees
KAPPA = 0.08  # gain of the measured orientation in the filter
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FRAME_DIM = 3 * NUM_J + 6 + 30  # per observation: joints, their speed, gyro, gravity, last action, sole points
POINTS = 5  # per foot: four corners and the middle


def sole_points() -> torch.Tensor:
    """(2, 5, 3) corners and middle of both soles in the frame of the ankle roll link."""
    m = mujoco.MjModel.from_xml_path(MJCF_PATH)
    out = []
    for name in FEET:
        b, v = m.body(name).id, []
        for g in np.flatnonzero((m.geom_bodyid == b) & (m.geom_contype > 0)):
            k = m.geom_dataid[g]
            x = m.mesh_vert[m.mesh_vertadr[k] :][: m.mesh_vertnum[k]]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            v.append(x @ R.reshape(3, 3).T + m.geom_pos[g])
        v = np.concatenate(v)
        low = v[v[:, 2] < v[:, 2].min() + 0.005]
        (x0, y0, z), (x1, y1, _) = low.min(0), low.max(0)
        out.append([[x0, y0, z], [x0, y1, z], [x1, y0, z], [x1, y1, z], [(x0 + x1) / 2, (y0 + y1) / 2, z]])
    return torch.tensor(np.array(out), dtype=torch.float32)


class LegKinematics:
    def __init__(self, kin, default_q):
        self.kin, self.default_q = kin, default_q
        self.feet = [kin.body_names.index(n) for n in FEET]
        self.points = sole_points().to(default_q.device)

    def __call__(self, q_rel):
        """Sole points (n, 10, 3) in the pelvis frame from the measured joint positions relative to the default pose."""
        n, dev = len(q_rel), q_rel.device
        z = torch.zeros(n, 3, device=dev)
        P, R, _, _ = self.kin.forward(
            z, torch.eye(3, device=dev).expand(n, 3, 3), z, z, q_rel + self.default_q, torch.zeros_like(q_rel), True
        )
        return (P[:, self.feet].unsqueeze(2) + self.points @ R[:, self.feet].transpose(-1, -2)).flatten(1, 2)


def measured_rotation(o, ref_R):
    """Pelvis orientation from the observed orientation relative to the reference (6D, noisy) and the reference."""
    x, y = o[..., 3 * NUM_J + 6 : 3 * NUM_J + 12].unflatten(-1, (3, 2)).unbind(-1)
    x = nn.functional.normalize(x, dim=-1)
    y = nn.functional.normalize(y - (x * y).sum(-1, keepdim=True) * x, dim=-1)
    rel = torch.stack((x, y, torch.linalg.cross(x, y)), -1)
    return ref_R @ rel.transpose(-1, -2)


def filter_rotation(R, gyro_old, gyro, measured):
    R = R @ so3_exp(0.5 * CONTROL_DT * (gyro_old + gyro))
    return R @ so3_exp(KAPPA * so3_log(R.transpose(-1, -2) @ measured))


def frame_features(o, points):
    return torch.cat(
        (o[..., :NUM_J], 0.1 * o[..., NUM_J : 2 * NUM_J], o[..., 2 * NUM_J : 3 * NUM_J + 6], points.flatten(-2)), -1
    )


class OdometerNet(nn.Module):
    def __init__(self, hidden=(512, 256)):
        super().__init__()
        self.hidden = tuple(hidden)
        size, layers = HIST * FRAME_DIM + (HIST - 1) * 2 * POINTS * 3, []
        for h in hidden:
            layers += [nn.Linear(size, h), nn.LayerNorm(h), nn.SiLU()]
            size = h
        self.net = nn.Sequential(*layers, nn.Linear(size, 2 * POINTS + 3))
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()
        self.register_buffer("mean", torch.zeros(FRAME_DIM))
        self.register_buffer("std", torch.ones(FRAME_DIM))

    def forward(self, frames, R, points):
        """World displacement of the pelvis (..., 3) over the last of the HIST - 1 steps.

        frames (..., HIST, FRAME_DIM), R (..., HIST, 3, 3) filtered orientation, points (..., HIST, 10, 3); oldest first.
        """
        w = points @ R.transpose(-1, -2)  # sole points relative to the pelvis, world axes
        move = w[..., :-1, :, :] - w[..., 1:, :, :]  # pelvis motion if that point stands still
        local = move @ R[..., 1:, :, :]  # the same in the pelvis frame
        x = torch.cat((((frames - self.mean) / self.std).flatten(-2), 50.0 * local.flatten(-3)), -1)
        y = self.net(x)
        still = (torch.softmax(y[..., :-3], -1).unsqueeze(-1) * move[..., -1, :, :]).sum(-2)
        return still + 0.02 * (R[..., -1, :, :] @ y[..., -3:].unsqueeze(-1)).squeeze(-1)


class Odometer:
    """Runs the network next to a simulator or robot and replaces the exact offset in the policy's observation."""

    def __init__(self, checkpoint, n, kin, motion, default_q, device):
        ck = (
            torch.load(checkpoint, map_location=device, weights_only=True)
            if isinstance(checkpoint, (str, bytes)) or hasattr(checkpoint, "__fspath__")
            else checkpoint
        )
        if not ROOT_FEEDBACK:
            raise ValueError("The policy does not observe its position (root_feedback is 0), an odometer has no effect")
        self.net = OdometerNet(ck["hidden"]).to(device)
        self.net.load_state_dict(ck["state"])
        self.net.requires_grad_(False).eval()
        self.motion, self.legs = motion, LegKinematics(kin, default_q)
        self.p = torch.zeros(n, 2, device=device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=device)
        self.frames = torch.zeros(n, HIST, FRAME_DIM, device=device)
        self.R = torch.eye(3, device=device).repeat(n, HIST, 1, 1)
        self.points = torch.zeros(n, HIST, 2 * POINTS, 3, device=device)
        self.gyro = torch.zeros(n, 3, device=device)

    def reset(self, ids, position):
        """Known horizontal position at the start (the robot is placed on its mark)."""
        self.p[ids] = position[..., :2]
        self.fresh[ids] = True

    @torch.no_grad()
    def update(self, o, f):
        """Take one (noisy) observation at the reference frames f; the observation with the estimated offset."""
        ref_R = self.motion.root_R[f]
        measured, gyro, points = measured_rotation(o, ref_R), o[:, 2 * NUM_J : 2 * NUM_J + 3], self.legs(o[:, :NUM_J])
        R = torch.where(self.fresh[:, None, None], measured, filter_rotation(self.R[:, -1], self.gyro, gyro, measured))
        x = frame_features(o, points)
        push = (
            lambda h, new: torch.where(
                self.fresh.view(-1, *[1] * new.dim()),
                new.unsqueeze(1).expand_as(h),  # noqa: E731
                torch.cat((h[:, 1:], new.unsqueeze(1)), 1),
            )
        )
        self.frames, self.R, self.points = push(self.frames, x), push(self.R, R), push(self.points, points)
        self.gyro = gyro.clone()
        self.p += torch.where(self.fresh[:, None], 0.0, self.net(self.frames, self.R, self.points)[:, :2])
        self.fresh[:] = False
        return with_offset(o, self.motion.root_p[f][:, :2] - self.p, R)


def with_offset(o, e, R):
    """Observation whose last three entries are the horizontal offset e (n, 2), limited and in the pelvis frame (mdp.obs)."""
    e = e * (ROOT_FEEDBACK / torch.sqrt((e**2).sum(-1, keepdim=True) + 1e-8)).clamp(max=1.0)
    return torch.cat((o[:, :-3], (R[:, :2, :] * e.unsqueeze(-1)).sum(-2)), -1)
