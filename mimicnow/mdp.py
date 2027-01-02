"""Analytic MDP heads shared by the simulator and the world model (paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: pelvis position, rotation matrix, world linear/angular
velocity of the pelvis link frame, joint positions and velocities. Reference body poses and
velocities are computed by forward kinematics at the requested frames only.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import torch

from .kinematics import RobotKinematics
from .motion import CONTROL_DT, MotionLib
from .robot import JOINT_NAMES, NUM_JOINTS, TRACKED_BODIES, motor_of
from .rotations import mat_to_6d, mat_to_quat, quat_to_mat, rot_angle_sq, yaw_mat

NUM_J = NUM_JOINTS
STATE_DIM = 13 + 2 * NUM_J  # position 3, quaternion 4, velocities 3 + 3, joints
# Root position feedback (off in the paper): the horizontal offset to the reference root, in the body frame (it has no
# jump when the robot bends over, unlike a heading frame) and limited to this length [m], is appended to the observation, so
# the policy can correct its drift. Needs a position estimate on a real robot. Read once, at import, like MIMICNOW_ROBOT.
ROOT_FEEDBACK = float(os.environ.get("MIMICNOW_ROOT_FEEDBACK", "0"))
OBS_DIM = 3 * NUM_J + 3 + 3 + 6 + (3 if ROOT_FEEDBACK else 0)
XI_DIM = 1 + NUM_J + 3 + 1 + 2  # friction, joint offsets, torso com offset, command delay (share of a control step), floor tilt
XI_COM = 1 + NUM_J  # first column of the torso com offset
XI_LATE = XI_COM + 3  # column of the command delay
XI_TILT = XI_LATE + 1  # first column of the floor tilt: gravity's direction along the floor's x and y (0, 0: level)
GOAL_DIM = 15 + 2 * NUM_J  # features of one goal frame (motion.goal)

# Table A.1 sensor noise (uniform half-widths), plus the reference-relative orientation
OBS_NOISE = torch.cat(
    (
        torch.full((NUM_J,), 0.01),
        torch.full((NUM_J,), 0.5),
        torch.full((3,), 0.2),
        torch.full((3,), 0.05),
        torch.zeros(NUM_J),
        torch.full((6,), 0.05),
        torch.full((OBS_DIM - 3 * NUM_J - 12,), 0.02),
    )
)
FEET = [i for i, n in enumerate(TRACKED_BODIES) if "ankle_roll" in n]
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13:13 + NUM_J], x[..., 13 + NUM_J:STATE_DIM]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(H.transpose(-1, -2) @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
        ),
        -1,
    )


INV_DIM = 1 + 6 + 3 + 3 + 2 * NUM_J


def gravity_frame(xi):
    """The simulated floor is always the plane z = 0; on a tilted floor gravity is not along -z. Returns the rotation from axes with gravity along
    -z, in which the robot's IMU measures, to the floor's: the smallest one."""
    x, y = -xi[..., XI_TILT], -xi[..., XI_TILT + 1]
    z = torch.sqrt((1 - x * x - y * y).clamp(min=0.5))
    k = 1 / (1 + z)
    return torch.stack((1 - k * x * x, -k * x * y, x, -k * x * y, 1 - k * y * y, y, -x, -y, z), -1).unflatten(-1, (3, 3))


def context_in_heading(S, xi):
    """The simulation context for a network that sees the state relative to the robot's heading: the tilt as well."""
    tilt = torch.cat((xi[..., XI_TILT:], torch.zeros_like(xi[..., :1])), -1)
    tilt = (yaw_mat(S[1]).transpose(-1, -2) @ tilt.unsqueeze(-1)).squeeze(-1)
    return torch.cat((xi[..., :XI_TILT], tilt[..., :2]), -1)


class MDP:
    def __init__(self, kin: RobotKinematics, motion: MotionLib, default_q: torch.Tensor, cfg: RewardCfg = RewardCfg()):
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        self.obs_noise = OBS_NOISE.to(dev)
        self.ref_down = None
        self.impact = self.guard_impact = self.feet_impact = self.hand_impact = self.torque = self.asymmetry = None  # impact.py, habits.py: set by the trainer if they have a weight
        self.speed_limit = torch.tensor([motor_of(n)[1] for n in JOINT_NAMES], device=dev)

    @torch.no_grad()
    def prepare_foot_contact(self, soles, margin=0.02, speed=0.5):
        """Which feet of the reference stand on the floor, per frame (needed by ``w_contact``).

        Reference motions sink into the floor or float by centimetres, so each clip has its own floor: the height its
        soles rarely go below. A foot is down when its sole's lowest corner is within ``margin`` of it and the foot is slower than
        ``speed``. ``soles``: corners of both soles in the frame of the ankle roll link (2, n, 3)."""
        self.soles, self.foot_z = soles.to(self.default_q.device), margin / 2
        m = self.motion
        z, v = [], []
        for f in torch.arange(len(m.root_p), device=m.root_p.device).split(1 << 16):
            p, R, w, _ = m.reference_bodies(f)
            z.append(self.sole_heights(p, R)), v.append(w[:, FEET, :2].norm(dim=-1))
        z, v = torch.cat(z), torch.cat(v)
        self.ref_down = torch.zeros_like(z)
        for a, b in zip(m.clip_start.tolist(), m.clip_end.tolist()):
            floor = z[a : b + 1].flatten().quantile(0.05)
            self.ref_down[a : b + 1] = ((z[a : b + 1] < floor + margin) & (v[a : b + 1] < speed)).float()
        return self.ref_down.mean()

    def sole_heights(self, body_p, body_R):
        """Height of the lowest corner of each sole (..., 2)."""
        return body_p[..., FEET, 2] + (body_R[..., FEET, 2, :].unsqueeze(-2) * self.soles).sum(-1).amin(-1)

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1:XI_COM]
        level = Rt @ gravity_frame(xi)  # the transposed orientation in the IMU's axes
        g_b = -level[..., 2]  # gravity's direction in the body frame
        rel = mat_to_6d(level @ self.motion.root_R[f])
        o = (q - self.default_q - dq0, qd, (Rt @ w.unsqueeze(-1)).squeeze(-1), g_b, a_prev, rel)
        if ROOT_FEEDBACK:
            e = (self.motion.root_p[f] - p)[..., :2]
            e = e * (ROOT_FEEDBACK / torch.sqrt((e**2).sum(-1, keepdim=True) + 1e-8)).clamp(max=1.)
            o += ((R[..., :2, :] * e.unsqueeze(-1)).sum(-2),)  # R^T (e_x, e_y, 0)
        return torch.cat(o, -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0, w_speed: float = 0.0):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f. ``w_contact`` adds the foot
        contact term (training in imagination only, an idea of InstantTrack and BlinkMimic): each foot is down when the
        reference's is, and does not slide while it is. ``w_speed`` is the cost of a joint moving faster than 80% of its motor's
        limit (imagination only as well): per joint, linear, 0.2 at the limit."""
        c, m = self.cfg, self.motion
        ref_body_p, ref_body_R, ref_body_v, ref_body_w = m.reference_bodies(f)
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(R @ rR.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + (dR.unsqueeze(-3) @ (ref_body_p - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
        ref_bR = dR.unsqueeze(-3) @ ref_body_R
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((ref_body_v - bv) ** 2).sum(-1).mean(-1)
        e_av = ((ref_body_w - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        r_track = (
            torch.exp(-e_pos / c.body_pos_std**2)
            + torch.exp(-e_ori / c.body_ori_std**2)
            + torch.exp(-e_lv / c.body_linvel_std**2)
            + torch.exp(-e_av / c.body_angvel_std**2)
            + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
            + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        )
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if w_contact:
            down = torch.sigmoid((self.foot_z - self.sole_heights(bp, bR)) / 0.005)  # smooth over 5 mm
            ref_down = self.ref_down[f]
            sliding = bv[..., FEET, :2].square().sum(-1)
            contact = 1 - (down - ref_down) ** 2 + ref_down * torch.exp(-sliding / 0.3**2)
            r = r + w_contact * contact.mean(-1) * CONTROL_DT
        if w_speed:
            r = r - w_speed * torch.relu(qd.abs() / self.speed_limit - 0.8).sum(-1) * CONTROL_DT
        if terms:
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
        return r

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        ref_body_p = m.reference_bodies(f)[0]
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(R @ rR.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + (dR.unsqueeze(-3) @ (ref_body_p - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
        e_body = (Ht.unsqueeze(-3) @ (ref_bp - bp).unsqueeze(-1)).squeeze(-1).flatten(-2)
        e_root = (Ht @ (rp - p).unsqueeze(-1)).squeeze(-1)
        rel = mat_to_6d(R.transpose(-1, -2) @ rR)
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, context_in_heading(S, xi)), -1)


CRITIC_EXTRA = NUM_J + len(TRACKED_BODIES) * 3 + 3 + 6 + XI_DIM


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    return torch.cat(((xi[..., :1] - 0.75) / 0.45, xi[..., 1:XI_COM] / 0.01, xi[..., XI_COM:XI_LATE] / 0.05,
                      (xi[..., XI_LATE:XI_TILT] - 0.5) / 0.29, xi[..., XI_TILT:] / 0.05), -1)


def late_action(a, a_prev, xi):
    """The mean action the motors see during a control step whose command arrives late: the previous one until then.
    An episode's first command (previous action exactly zero) is not late."""
    late = xi[..., XI_LATE:XI_LATE + 1] * (a_prev != 0).any(-1, keepdim=True)
    return a + late * (a_prev - a)
