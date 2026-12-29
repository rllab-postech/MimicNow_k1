"""Left-right (sagittal-plane) mirror maps for the policy inputs and actions.

Reflection y -> -y: joints swap left/right, and roll and yaw joints change sign (pitch, knee and elbow keep it);
polar vectors in a body or heading frame negate y, angular velocities (axial vectors) negate x and z, and a
rotation matrix becomes M R M with M = diag(1, -1, 1). The maps are checked against the dataset's own mirrored clips
(``X`` vs ``X_M``). They make the policy exactly reflection-equivariant (networks.Policy.set_symmetric):
pi(M o, M g) = M pi(o, g), so a clip and its mirror twin share their skill.
"""
import torch

from .mdp import GOAL_DIM, NUM_J, OBS_DIM
from .robot import JOINT_NAMES


def _joint_maps():
    perm, sign = [], []
    for name in JOINT_NAMES:
        other = name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        perm.append(JOINT_NAMES.index(other))
        sign.append(-1. if ("_roll_" in name or "_yaw_" in name) else 1.)
    return perm, sign


JOINT_PERM, JOINT_SIGN = _joint_maps()
VEC = (1., -1., 1.)       # polar vector (position, linear velocity, gravity)
AXIAL = (-1., 1., -1.)    # axial vector (angular velocity)
ROT6 = (1., -1., -1., 1., 1., -1.)  # first two columns of M R M, flattened row-major (mat_to_6d)


class Mirror:
    """Index/sign maps of the observation, the goal (``goal_frames`` frames) and the action, on ``device``."""

    def __init__(self, goal_frames, device):
        J = list(range(NUM_J))
        jp = lambda off: [off + JOINT_PERM[i] for i in J]  # noqa: E731
        js = list(JOINT_SIGN)
        # Observation: q - q0 (J), qd (J), body angular velocity (3), body gravity (3), previous action (J), rel rot (6).
        N = NUM_J
        obs_perm = jp(0) + jp(N) + list(range(2 * N, 2 * N + 6)) + jp(2 * N + 6) + list(range(3 * N + 6, 3 * N + 12))
        obs_sign = js + js + list(AXIAL) + list(VEC) + js + list(ROT6)
        # Goal frame: dp (3), rot (6), v (3), w (3), q (J), qd * 0.1 (J).
        g_perm = [0, 1, 2] + list(range(3, 9)) + [9, 10, 11] + [12, 13, 14] + jp(15) + jp(15 + N)
        g_sign = list(VEC) + list(ROT6) + list(VEC) + list(AXIAL) + js + js
        if OBS_DIM > len(obs_perm):  # root position feedback (3)
            obs_perm += list(range(3 * N + 12, 3 * N + 15))
            obs_sign += list(VEC)
        assert len(obs_perm) == OBS_DIM and len(g_perm) == GOAL_DIM
        G = len(g_perm)
        goal_perm = [k * G + i for k in range(goal_frames) for i in g_perm]
        t = lambda x, dt=torch.long: torch.tensor(x, device=device, dtype=dt)  # noqa: E731
        self.obs_perm, self.obs_sign = t(obs_perm), t(obs_sign, torch.float32)
        self.goal_perm, self.goal_sign = t(goal_perm), t(g_sign * goal_frames, torch.float32)
        self.act_perm, self.act_sign = t(JOINT_PERM), t(JOINT_SIGN, torch.float32)
