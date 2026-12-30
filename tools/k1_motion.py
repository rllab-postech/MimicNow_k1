"""Motions of the K1 as arrays: states, rotations and the height of the feet (used by the tools that change motions).

States have one row per 50 Hz frame, as tools/prepare_bones_seed.py writes them: root position (3), root rotation matrix (9), root velocity (3),
root angular velocity (3), joint angles (23), joint velocities (23). Quaternions are wxyz.
"""

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

FPS = 50


def quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        -1,
    )


def quat_to_mat(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    )


def mat_to_quat(R):
    return Rotation.from_matrix(R).as_quat()[..., [3, 0, 1, 2]]


def continuous(quat):
    """The same rotations without jumps between q and -q."""
    return quat * np.cumprod(np.where(np.r_[1.0, (quat[1:] * quat[:-1]).sum(1)] < 0, -1.0, 1.0))[:, None]


def angular_velocity(q):
    """World angular velocity of a unit quaternion track, by central differences of the rotation."""
    lo, hi = np.maximum(np.arange(len(q)) - 1, 0), np.minimum(np.arange(len(q)) + 1, len(q) - 1)
    d = quat_mul(q[hi], q[lo] * np.array([1.0, -1.0, -1.0, -1.0]))
    d = d * np.where(d[:, :1] < 0, -1.0, 1.0)
    s = np.linalg.norm(d[:, 1:], axis=1, keepdims=True)
    angle = 2 * np.arctan2(s, d[:, :1])
    return d[:, 1:] / np.maximum(s, 1e-12) * angle * (FPS / (hi - lo))[:, None]


def make_states(p, quat, q):
    """States of root positions, root quaternions and joint angles; velocities are central differences (one-sided at the ends)."""
    v, qd, w = np.gradient(p, 1 / FPS, axis=0), np.gradient(q, 1 / FPS, axis=0), angular_velocity(quat)
    return np.concatenate((p, quat_to_mat(quat), v, w, q, qd), 1).astype(np.float32)


def split_states(states):
    """Root positions, root rotation matrices and joint angles of states."""
    x, J = states.astype(np.float64), (states.shape[1] - 18) // 2
    return x[:, :3], x[:, 3:12].reshape(-1, 3, 3), x[:, 18 : 18 + J]


def resample(p, quat, q, fps):
    """Root position, unit root quaternion (wxyz) and joints from ``fps`` to 50 Hz."""
    if len(p) < 2:
        raise ValueError("A motion needs at least two frames")
    t = np.arange(int(np.floor((len(p) - 1) / fps * FPS + 1e-9)) + 1) / FPS * fps
    i = np.minimum(t.astype(int), len(p) - 2)
    u = (t - i)[:, None]
    a, b = quat[i], quat[i + 1]
    dot = (a * b).sum(1, keepdims=True)
    b, dot = np.where(dot < 0, -b, b), np.abs(dot).clip(max=1.0)
    angle = np.arccos(dot)
    near = angle < 1e-6
    s = np.where(near, 1.0, np.sin(angle))
    rot = np.where(near, 1 - u, np.sin((1 - u) * angle) / s) * a + np.where(near, u, np.sin(u * angle) / s) * b
    return (p[i] * (1 - u) + p[i + 1] * u, rot / np.linalg.norm(rot, axis=1, keepdims=True), q[i] * (1 - u) + q[i + 1] * u)


def smooth_track(x, cutoff):
    """Zero-phase low-pass (Butterworth, 2nd order, both ways) of a 50 Hz track."""
    return filtfilt(*butter(2, cutoff / (FPS / 2)), x, axis=0) if len(x) > 12 else x


def foot_heights(p, quat, q, joint_names, xml):
    """Lowest point of the two feet's collision geometry in every frame [m]."""
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    adr = [m.jnt_qposadr[m.joint(n).id] for n in joint_names]
    feet = []
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name.endswith("ankle_roll_link") and m.geom_contype[g]:
            k = m.geom_dataid[g]
            feet.append((g, m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]))
    out = np.empty(len(p))
    for t in range(len(p)):
        d.qpos[:3], d.qpos[3:7], d.qpos[adr] = p[t], quat[t], q[t]
        mujoco.mj_kinematics(m, d)
        out[t] = min((v @ d.geom_xmat[g].reshape(3, 3)[2]).min() + d.geom_xpos[g, 2] for g, v in feet)
    return out


def floor_height(height, flight=0.8):
    """Floor under the feet: their lowest point within ``flight`` seconds, smoothed. Extraction from video lets the floor drift by
    many cm; a hop is over within this time and stays a hop, a longer gap below the feet is drift."""
    size = min(int(flight * FPS), len(height)) | 1
    return gaussian_filter1d(minimum_filter1d(height, size, mode="nearest"), 0.2 * FPS, mode="nearest")
