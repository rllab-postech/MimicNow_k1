"""Cost of coming down hard on the floor, for rolls (``reward_impact``, ``reward_impact_guard``): imagination only, the evaluation does not
count it."""

import mujoco
import numpy as np
import torch

from .motion import CONTROL_DT
from .robot import MJCF_PATH

HARD_PARTS = ("pelvis", "hip", "torso", "head")  # links that must not hit the floor; hands, knees and feet may


class FloorImpact:
    """How fast the hard parts of the robot are on their way into the floor. Knows them as outermost points of their collision meshes."""

    def __init__(self, kin, device, directions=16, parts=HARD_PARTS):
        m = mujoco.MjModel.from_xml_path(MJCF_PATH)
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        directions = np.random.default_rng(0).normal(size=(directions, 3))
        self.parts, body, at = [], [], []
        for g in np.flatnonzero((m.geom_contype > 0) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
            b = int(m.geom_bodyid[g])
            if not any(k in m.body(b).name for k in parts):
                continue
            self.parts.append(m.body(b).name)
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k] :][: m.mesh_vertnum[k]]
            v = v[np.unique((v @ directions.T).argmax(0))] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            while m.body(b).name not in kin.body_names:  # fixed to its parent
                b = int(m.body_parentid[b])
            at.append((v - d.xpos[b]) @ d.xmat[b].reshape(3, 3))
            body += [kin.body_names.index(m.body(b).name)] * len(v)
        self.set_points(kin, device, body, np.concatenate(at))

    def set_points(self, kin, device, body, at, radius=0.0, near=0.05):
        self.kin, self.near = kin, near
        self.body = torch.tensor(body, device=device)
        self.at = torch.tensor(np.asarray(at), dtype=torch.float32, device=device)
        self.radius = torch.tensor(radius, dtype=torch.float32, device=device)

    def __call__(self, S, free=0.5):
        """Downward speed [m/s] above ``free`` of the points within about ``self.near`` [m] of the floor, largest over the points."""
        P, B, V, W = self.kin.forward(*S, all_bodies=True)
        arm = (B[..., self.body, :, :] @ self.at.unsqueeze(-1)).squeeze(-1)
        z, w = P[..., self.body, 2] + arm[..., 2] - self.radius, W[..., self.body, :]
        down = -(V[..., self.body, 2] + w[..., 0] * arm[..., 1] - w[..., 1] * arm[..., 0])
        cost = torch.relu(down - free) * torch.sigmoid((self.near - z) / 0.01)
        return cost.amax(-1) * CONTROL_DT


class GuardImpact(FloorImpact):
    """The same for a guard on the robot (collision shapes named ``guard_*``: capsules and spheres). It reaches the floor before the links
    behind it, so ``FloorImpact`` alone does not see it land."""

    def __init__(self, kin, device):
        m = mujoco.MjModel.from_xml_path(MJCF_PATH)
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        self.parts, body, at, radius = [], [], [], []
        capsule, sphere = int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_SPHERE)
        for g in np.flatnonzero(m.geom_contype > 0):
            name, kind, b = m.geom(g).name, int(m.geom_type[g]), int(m.geom_bodyid[g])
            if not name.startswith("guard_") or kind not in (capsule, sphere):
                continue
            self.parts.append(name)
            while m.body(b).name not in kin.body_names:  # fixed to its parent
                b = int(m.body_parentid[b])
            half = m.geom_size[g, 1] if kind == capsule else 0.0
            for end in (-half, half) if half else (0.0,):
                x = d.geom_xpos[g] + end * d.geom_xmat[g].reshape(3, 3)[:, 2]
                at.append((x - d.xpos[b]) @ d.xmat[b].reshape(3, 3))
                body.append(kin.body_names.index(m.body(b).name))
                radius.append(m.geom_size[g, 0])
        if not body:
            raise ValueError("reward_impact_guard needs a robot with collision capsules or spheres named guard_* (robot: k1_guard)")
        self.set_points(kin, device, body, at, radius, near=0.03)


class FeetImpact(FloorImpact):
    """The same for the soles: feet may meet the floor, but the reference sets them down with 1 to 1.7 m/s after a roll."""

    def __init__(self, kin, device):
        from .odometer import sole_points

        points = np.asarray(sole_points())
        feet = [kin.body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
        self.parts = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self.set_points(kin, device, np.repeat(feet, points.shape[1]), points.reshape(-1, 3))

    def __call__(self, S, free=1.2):
        return super().__call__(S, free)


class HandImpact(FloorImpact):
    """The same for the hands: they have to catch the robot before a roll, but a dive out of running drops them with 2 m/s and more."""

    def __init__(self, kin, device):
        super().__init__(kin, device, parts=("rubber_hand",))

    def __call__(self, S, free=0.8):
        return super().__call__(S, free)
