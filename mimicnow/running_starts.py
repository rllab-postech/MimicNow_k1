"""Starts of a motion out of another policy, e.g. a roll out of running (``entry_states``).

The robot's program can leave its walking state for a motion at any time. The robot is then somewhere in a running step, not in the motion's
first frame, its last command is the running policy's, and the program blends from it to the motion's commands over ``BLEND`` control steps.
Clips whose name ends with ``_entry`` are motions cut for that. A share of all training resets starts one of them like this, in a state the
walking or running policy was in, turned to the heading of the clip's first frame as the robot's program does.

The states are an .npz file with one row per state: ``z`` height of the pelvis [m], ``R`` its orientation (3 x 3, body to world), ``v`` and ``w``
its velocities in the world [m/s, rad/s], ``q`` and ``qd`` joint positions and speeds, ``target`` the joint positions the running policy asked
for last; ``joints`` names the columns of the last three.
"""

import numpy as np
import torch

from .robot import JOINT_NAMES

BLEND = 5


class RunningStarts:
    def __init__(self, path, motion, default_q, alpha, share, device):
        x = np.load(path)
        names = [str(n) for n in x["joints"]]
        assert sorted(names) == sorted(JOINT_NAMES), names
        order = [names.index(n) for n in JOINT_NAMES]
        t = lambda v: torch.tensor(v, dtype=torch.float32, device=device)  # noqa: E731
        self.z, self.R, self.v, self.w = t(x["z"]), t(x["R"]), t(x["v"]), t(x["w"])
        self.q, self.qd = t(x["q"][:, order]), t(x["qd"][:, order])
        self.action = (
            t(x["target"][:, order]) - default_q
        ) / alpha  # the running policy's last command in units of the motion policy's action
        entry = torch.tensor([n.endswith("_entry") for n in motion.names], device=device)
        if not entry.any():
            raise ValueError("entry_states needs clips named *_entry")
        self.motion, self.share = motion, share
        self.starts = motion.clip_start[entry]

    def choose(self, mask, frames):
        """(which environments start out of running, their frames)."""
        use = mask & (torch.rand(len(frames), device=frames.device) < self.share)
        return use, torch.where(use, self.starts[torch.randint(0, len(self.starts), (len(frames),), device=frames.device)], frames)

    def states(self, frames):
        """A random state for every frame: p, R, v, w, q, qd and the running policy's last command."""
        k = torch.randint(0, len(self.z), (len(frames),), device=frames.device)
        p, ref = self.motion.ref_state(frames)[:2]
        D = ref.to(self.R.dtype) @ self.R[k].transpose(-1, -2)
        a = torch.atan2(D[:, 1, 0] - D[:, 0, 1], D[:, 0, 0] + D[:, 1, 1])
        c, s, o, one = a.cos(), a.sin(), torch.zeros_like(a), torch.ones_like(a)
        turn = torch.stack((c, -s, o, s, c, o, o, o, one), -1).view(-1, 3, 3)
        rotate = lambda v: (turn @ v.unsqueeze(-1)).squeeze(-1)  # noqa: E731
        p = torch.cat((p[:, :2], self.z[k, None]), -1)
        return p, turn @ self.R[k], rotate(self.v[k]), rotate(self.w[k]), self.q[k], self.qd[k], self.action[k]
