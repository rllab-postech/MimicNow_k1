"""Cost of coming down hard on the floor, for rolls (``reward_impact``): imagination only, the evaluation does not count it."""

import mujoco
import numpy as np
import torch

from .motion import CONTROL_DT
from .robot import MJCF_PATH

HARD_PARTS = ("pelvis", "hip", "torso", "head")  # links that must not hit the floor; hands, knees and feet may


class FloorImpact:
    """How fast the hard parts of the robot are on their way into the floor. Knows them as outermost points of their collision meshes."""

    def __init__(self, kin, device, directions=16):
        m = mujoco.MjModel.from_xml_path(MJCF_PATH)
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        directions = np.random.default_rng(0).normal(size=(directions, 3))
        self.parts, body, at = [], [], []
        for g in np.flatnonzero((m.geom_contype > 0) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
            b = int(m.geom_bodyid[g])
            if not any(k in m.body(b).name for k in HARD_PARTS):
                continue
            self.parts.append(m.body(b).name)
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k] :][: m.mesh_vertnum[k]]
            v = v[np.unique((v @ directions.T).argmax(0))] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            while m.body(b).name not in kin.body_names:  # fixed to its parent
                b = int(m.body_parentid[b])
            at.append((v - d.xpos[b]) @ d.xmat[b].reshape(3, 3))
            body += [kin.body_names.index(m.body(b).name)] * len(v)
        self.kin = kin
        self.body = torch.tensor(body, device=device)
        self.at = torch.tensor(np.concatenate(at), dtype=torch.float32, device=device)

    def __call__(self, S, near=0.05, free=0.5):
        """Downward speed [m/s] above ``free`` of the points within about ``near`` [m] of the floor, largest over the points."""
        P, B, V, W = self.kin.forward(*S, all_bodies=True)
        arm = (B[..., self.body, :, :] @ self.at.unsqueeze(-1)).squeeze(-1)
        z, w = P[..., self.body, 2] + arm[..., 2], W[..., self.body, :]
        down = -(V[..., self.body, 2] + w[..., 0] * arm[..., 1] - w[..., 1] * arm[..., 0])
        cost = torch.relu(down - free) * torch.sigmoid((near - z) / 0.01)
        return cost.amax(-1) * CONTROL_DT
