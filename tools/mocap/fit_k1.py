"""Fit the K1 to the keypoints of a person (human.py) over a whole motion at once, by gradient descent.

The K1's limbs point where the person's do. On top of that the robot has to move as a body can: no part goes through the floor, what touches it does
not slide, the centre of mass flies on a parabola while nothing touches, joints stay within their limits and 78% of their motors' speed, limbs
clear each other and the head stays off the floor. The K1's trunk cannot bend, so where a person rolls over a round back, it finds its own way.
"""

import os
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.spatial.transform import Rotation
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
os.environ.setdefault("MIMICNOW_ROBOT", "k1")
from human import FPS, POINTS  # noqa: E402
from mimicnow import robot  # noqa: E402
from mimicnow.kinematics import RobotKinematics  # noqa: E402
from mimicnow.self_collision import BodyGapNet, LegGapNet, _load_gap_net  # noqa: E402

SCALE = 0.72  # leg length of the K1 / of the library's people
SPEED_SHARE, HEAD_HEIGHT = 0.78, 0.05
GRAVITY = 9.81


def tensor(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def surface_points(m, g, directions):
    """Points on the outside of a collision geometry, in its frame: the farthest one in every direction."""
    kind, size = m.geom_type[g], m.geom_size[g]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        k = m.geom_dataid[g]
        points = m.mesh_vert[m.mesh_vertadr[k] :][: m.mesh_vertnum[k]]
    elif kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        half = [0, 0, 0 if kind == mujoco.mjtGeom.mjGEOM_SPHERE else size[1]]
        return np.concatenate((directions[:26] * size[0] + half, directions[:26] * size[0] - half))
    else:
        points = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
    return points[np.unique((points @ directions.T).argmax(0))]


class Body:
    """The K1 for the fit: surface points, masses and segment directions, each in the frame of the link that carries it."""

    def __init__(self):
        self.m = m = mujoco.MjModel.from_xml_path(str(robot.MJCF_PATH))
        self.d = d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        self.kin = RobotKinematics("cpu")
        self.names, self.joints = self.kin.body_names, robot.JOINT_NAMES
        directions = unit(np.random.default_rng(0).normal(size=(60, 3)))
        points, owner, head = [], [], []
        for g in np.flatnonzero(m.geom_contype):
            link = self.carrier(m.geom_bodyid[g])
            local = surface_points(m, g, directions)
            world = local @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            points.append((world - d.xpos[link]) @ self.axes(link))
            owner += [self.names.index(m.body(link).name)] * len(local)
            head += [m.body(m.geom_bodyid[g]).name == "head_link"] * len(local)
        self.points, self.owner, self.head = tensor(np.concatenate(points)), torch.tensor(owner), torch.tensor(head)
        mass, centre = np.zeros(len(self.names)), np.zeros((len(self.names), 3))
        for i in range(1, m.nbody):
            link = self.carrier(i)
            k = self.names.index(m.body(link).name)
            mass[k] += m.body_mass[i]
            centre[k] += m.body_mass[i] * ((d.xipos[i] - d.xpos[link]) @ self.axes(link))
        self.centre, self.mass = tensor(centre / np.maximum(mass, 1e-9)[:, None]), tensor(mass / mass.sum())
        self.low, self.high = self.kin.q_lo + 0.02, self.kin.q_hi - 0.02
        self.motor_speed = tensor([robot.motor_of(n)[1] for n in self.joints])
        self.legs = [i for i, n in enumerate(self.joints) if any(k in n for k in ("hip", "knee", "ankle"))]
        legs, bodies = _load_gap_net("leg_gap_net.pt"), _load_gap_net("body_gap_net.pt")
        self.leg_gap, self.body_gap = LegGapNet(), BodyGapNet(bodies["n_pairs"])
        self.leg_gap.load_state_dict(legs["state"]), self.body_gap.load_state_dict(bodies["state"])
        self.leg_gap.requires_grad_(False), self.body_gap.requires_grad_(False)

    def carrier(self, i):
        """The link with a joint that body ``i`` belongs to."""
        while self.m.body(i).name not in self.names:
            i = self.m.body_parentid[i]
        return i

    def axes(self, i):
        return self.d.xmat[i].reshape(3, 3)

    def at(self, name):
        """Position of a link while all joints are zero."""
        return self.d.xpos[self.m.body(name).id]


class Target:
    """What the person does: directions of the limbs, path of the hips, and when the body is on the floor or in the air."""

    def __init__(self, x, body, flight, rolling):
        """``flight``, ``rolling``: start and end [s] of the dive through the air, and of the time in which any part of the body may touch the floor;
        at other times only the feet do."""
        point = lambda name: x[:, POINTS.index(name)]  # noqa: E731
        t = np.arange(len(x)) / FPS
        self.air = (t >= flight[0]) & (t <= flight[1])
        self.rolling = (t > rolling[0]) & (t < rolling[1])
        feet = x[:, [POINTS.index(s + k) for s in ("Left", "Right") for k in ("Foot", "ToeBase", "ToeBase_end")], 2].min(1)
        floor = minimum_filter1d(np.where(self.rolling, np.inf, feet), 35)  # the recordings' floors differ by some cm
        known = np.isfinite(floor)
        floor = gaussian_filter1d(np.interp(t, t[known], floor[known]), 8)
        self.clearance = tensor(np.where(self.rolling, 0, np.maximum(feet - floor - 0.015, 0)) * SCALE)
        x = x.copy()
        x[..., 2] -= floor[:, None]
        self.segments, first = [], slice(0, 15)  # the person stands still at first: how it leans then is upright for the K1
        up = unit((point("LeftArm") + point("RightArm")) / 2 - point("Hips"))
        ahead = sum(x[0, POINTS.index(f"{s}ToeBase")] - x[0, POINTS.index(f"{s}Foot")] for s in ("Left", "Right"))
        ahead = unit(ahead * [1, 1, 0])
        rest = up[first].mean(0)
        lean = np.arctan2(rest @ ahead, rest[2])
        upright, left = [np.sin(lean), 0, np.cos(lean)], [0, 1, 0]
        shoulders, hips = unit(point("LeftArm") - point("RightArm")), unit(point("LeftUpLeg") - point("RightUpLeg"))
        self.add(body, "torso_link", upright, up, 4.0), self.add(body, "torso_link", left, shoulders, 2.0)
        self.add(body, "pelvis", upright, up, 1.0), self.add(body, "pelvis", left, hips, 2.0)
        for s, S in (("left", "Left"), ("right", "Right")):
            sole = point(f"{S}ToeBase_end") - point(f"{S}Foot")
            slope = np.arctan2(-sole[first, 2], np.linalg.norm(sole[first, :2], axis=1)).mean()
            knee, ankle, elbow = body.at(f"{s}_knee_link"), body.at(f"{s}_ankle_roll_link"), body.at(f"{s}_elbow_link")
            self.add(body, f"{s}_hip_yaw_link", knee - body.at(f"{s}_hip_roll_link"), point(f"{S}Leg") - point(f"{S}UpLeg"), 2.0)
            self.add(body, f"{s}_knee_link", ankle - knee, point(f"{S}Foot") - point(f"{S}Leg"), 2.0)
            self.add(body, f"{s}_ankle_roll_link", [np.cos(slope), 0, -np.sin(slope)], sole, 0.5)
            self.add(
                body, f"{s}_shoulder_yaw_link", elbow - body.at(f"{s}_shoulder_roll_link"), point(f"{S}ForeArm") - point(f"{S}Arm"), 1.0
            )
            hand = body.at(f"{s}_wrist_roll_rubber_hand")
            self.add(body, f"{s}_elbow_link", hand - elbow, point(f"{S}Hand") - point(f"{S}ForeArm"), 0.6)
        self.link = torch.tensor([k for k, *_ in self.segments])
        self.local, self.direction = torch.stack([v for _, v, _, _ in self.segments]), torch.stack([v for _, _, v, _ in self.segments], 1)
        self.weight = tensor([w for *_, w in self.segments])
        side = shoulders + hips
        side = unit(side - (side * up).sum(1, keepdims=True) * up)
        level = Rotation.from_euler("y", lean).as_matrix()
        self.R = tensor(np.stack((np.cross(side, up), side, up), -1)) @ tensor(level.T)
        hips = x[:, POINTS.index("Hips")] * SCALE
        self.v = tensor(np.gradient(hips, 1 / FPS, axis=0))
        self.p = tensor(hips)
        self.p[:, 2] = (self.p[:, 2] + body.at("pelvis")[2] - self.p[0, 2]).clamp(min=0.17)

    def add(self, body, link, along, direction, weight):
        """The K1's direction ``along`` (all joints zero) on a link follows the person's ``direction``."""
        local = unit(np.asarray(along, float)) @ body.axes(body.m.body(link).id)
        self.segments.append((body.names.index(link), tensor(local), tensor(unit(direction)), weight))


def rotation(w):
    """Rotation matrices of rotation vectors, smooth at zero."""
    angle = (w * w).sum(-1, keepdim=True).add(1e-12).sqrt()
    k, K = w / angle, torch.zeros(len(w), 3, 3)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    return torch.eye(3) + angle.sin()[..., None] * K + (1 - angle.cos()[..., None]) * (K @ K)


class Fit:
    def __init__(self, x, body, flight, rolling):
        self.body, self.target = body, Target(x, body, flight, rolling)
        N, J = len(x), len(body.joints)
        self.shift, self.turn, self.q = torch.zeros(N, 3), torch.zeros(N, 3), torch.zeros(N, J)
        for name, angle in dict(knee=0.5, hip_pitch=-0.3).items():
            self.q[:, [body.joints.index(f"{s}_{name}_joint") for s in ("left", "right")]] = angle
        self.q[:, body.joints.index("left_shoulder_roll_joint")] = 0.3
        self.q[:, body.joints.index("right_shoulder_roll_joint")] = -0.3
        self.still = torch.zeros(N, 3), torch.zeros(N, J)

    def costs(self, strict):
        """Named costs, and the quantities that the report needs. ``strict`` (0..1) is the weight of the physical ones."""
        b, target, q, N = self.body, self.target, self.q, len(self.q)
        p, R = target.p + self.shift, target.R @ rotation(self.turn)
        P, B, _, _ = b.kin.forward(p, R, self.still[0], self.still[0], q, self.still[1], all_bodies=True)
        directions = (B[:, target.link] @ target.local[None, :, :, None]).squeeze(-1)
        points = (B[:, b.owner] @ b.points[None, :, :, None]).squeeze(-1) + P[:, b.owner]
        lowest = points[..., 2].min(1).values
        centre = (((B @ b.centre[None, :, :, None]).squeeze(-1) + P) * b.mass[None, :, None]).sum(1)
        rate = lambda x: (x[1:] - x[:-1]) * FPS  # noqa: E731
        qd, v, fall = rate(q), rate(p), rate(rate(centre))
        spin = rate(rate(R.flatten(1)))
        near = torch.sigmoid((0.012 - points[:-1, :, 2]) / 0.004).detach() * torch.sigmoid((0.012 - points[1:, :, 2]) / 0.004).detach()
        slip = (near * (rate(points)[..., :2] ** 2).sum(-1)).sum(1) / (near.sum(1) + 1)
        air, rolling = torch.tensor(target.air), tensor(target.rolling)
        gravity = tensor([0, 0, -GRAVITY])
        short = lambda x: torch.relu(x) ** 2  # noqa: E731
        error = 1 - (directions * target.direction).sum(-1)
        costs = {
            "pose": 10 * (target.weight * error).sum(1).mean(),
            "path": ((p - target.p)[:, :2] ** 2).sum(1).mean() + 0.15 * ((v - target.v[1:])[:, :2] ** 2).sum(1).mean(),
            "height": 4 * ((p - target.p)[:, 2] ** 2 * (1 - 0.7 * rolling)).mean(),
            "through the floor": 1000 * short(-points[..., 2]).sum(1).mean(),
            "touching": 600 * ((lowest - target.clearance) ** 2 * ~air).mean(),
            "sliding": 3 * strict * slip.mean(),
            "flight": 0.06 * strict * ((fall - gravity) ** 2 * air[1:-1, None]).sum(1).mean(),
            "pulled down": 0.02 * strict * short(-GRAVITY - fall[:, 2]).mean(),
            "impact": 0.002 * strict * short(fall.norm(dim=1) - 25).mean(),
            "joint limits": 200 * (short(b.low - q) + short(q - b.high)).sum(1).mean(),
            "motor speed": strict * short(qd.abs() - SPEED_SHARE * b.motor_speed).sum(1).mean(),
            "smooth": (0.3 + strict) * 1.2e-5 * (rate(qd) ** 2).sum(1).mean()
            + 1e-5 * (spin**2).sum(1).mean()
            + 1e-4 * (rate(v) ** 2).sum(1).mean(),
            "itself": 400 * strict * (short(0.015 - b.leg_gap(q[:, b.legs])).mean() + short(0.01 - b.body_gap(q)).sum(1).mean()),
            "head": 300 * strict * short(HEAD_HEIGHT - points[:, b.head, 2]).sum(1).mean(),
            "small angles": 0.02 * (q**2).sum(1).mean(),
            "standing at the ends": 20 * ((qd[0] ** 2).sum() + (qd[-1] ** 2).sum()) / N,
        }
        return costs, dict(p=p, R=R, qd=qd, error=error, points=points, slip=slip, fall=fall)

    def solve(self, steps=1300):
        unknown = self.shift, self.turn, self.q
        for x in unknown:
            x.requires_grad_(True)
        optimizer = torch.optim.Adam([dict(params=[x], lr=lr) for x, lr in zip(unknown, (0.01, 0.02, 0.04))])
        decay = lambda i: 1.0 if i < steps / 2 else max(0.02, 2 - 2 * i / steps)  # noqa: E731
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, decay)
        for i in range(steps):
            strict = min(1.0, max(0.02, (i / steps - 0.12) / 0.3))  # first the pose, then the physics
            loss = sum(self.costs(strict)[0].values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step(), schedule.step()
        for x in unknown:
            x.requires_grad_(False)

    def result(self):
        """Rows of root position, root quaternion (xyzw) and joint angles, and lines that say how good they are."""
        b, state = self.body, self.costs(1.0)[1]
        degrees = torch.rad2deg(torch.arccos((1 - state["error"]).clamp(-1, 1))).numpy()
        rolling, points, speed = self.target.rolling, state["points"], state["qd"].abs() / b.motor_speed
        tilt = np.degrees(np.arccos(state["R"][:, 2, 2].numpy().clip(-1, 1)).max())
        lines = [
            f"limb directions differ from the person's by {degrees[~rolling].mean():.1f} deg"
            + (f", in the roll by {degrees[rolling].mean():.1f}" if rolling.any() else ""),
            f"fastest joint {b.joints[speed.max(0).values.argmax()]} at {speed.max():.0%} of its motor's limit; the pelvis tilts by up to {tilt:.0f} deg",
            f"deepest point {100 * min(points[..., 2].min(), 0):.1f} cm, head at least {100 * points[:, b.head, 2].min():.1f} cm above the floor; "
            f"what touches it slides with {state['slip'].mean().sqrt():.2f} m/s (RMS)",
        ]
        quat = Rotation.from_matrix(state["R"].numpy()).as_quat()
        return np.concatenate((state["p"].numpy(), quat, self.q.numpy()), 1), lines
