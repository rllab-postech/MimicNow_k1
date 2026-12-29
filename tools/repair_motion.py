"""Repairs of single passages of a K1 motion (tools/prepare_k1.py --bridge, --lowest)."""

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

FPS = 50
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")


def bridge(p, R, q, start, end):
    """Replace the passage from ``start`` to ``end`` [s] by a smooth transition: for moments the extraction got wrong. Turns the short way."""
    a, b = round(start * FPS), min(round(end * FPS), len(p) - 1)
    u = np.arange(b - a + 1) / (b - a)
    u = u * u * u * (10 - 15 * u + 6 * u * u)
    p, R, q = p.copy(), R.copy(), q.copy()
    p[a : b + 1] = p[a] * (1 - u[:, None]) + p[b] * u[:, None]
    q[a : b + 1] = q[a] * (1 - u[:, None]) + q[b] * u[:, None]
    R[a : b + 1] = Slerp([0, 1], Rotation.from_matrix(R[[a, b]]))(u).as_matrix()
    return p, R, q


def limit_crouch(p, R, q, names, xml, lowest, ease=0.35):
    """Keep the pelvis above ``lowest`` [m]: kneeling and squatting on the heels become a lunge on both feet.

    Around such a passage both feet are put on the floor, the pelvis is raised and moved until the centre of mass is above the feet, and the leg joints
    are solved for it. The upper body does not change. Returns the motion and one line per passage."""
    low = p[:, 2] < lowest
    if not low.any():
        return p, R, q, []
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    adr = [m.jnt_qposadr[m.joint(n).id] for n in names]
    ankles = [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
    knees = [m.body(f"{s}_knee_link").id for s in ("left", "right")]
    joints = [[m.joint(f"{s}_{j}_joint").id for j in LEG] for s in ("left", "right")]
    geoms = [next(g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] == b) for b in ankles]
    soles = [m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]] :][: m.mesh_vertnum[m.geom_dataid[g]]] for g in geoms]

    def pose(i):
        d.qpos[:3], d.qpos[3:7], d.qpos[adr] = p[i], Rotation.from_matrix(R[i]).as_quat()[[3, 0, 1, 2]], q[i]
        mujoco.mj_forward(m, d)

    edge = np.flatnonzero(np.diff(np.r_[0, low.astype(int), 0]))
    spans, lines = [], []
    for a, b in zip(edge[::2], edge[1::2]):  # passages closer than a second belong together
        if spans and a - spans[-1][1] < FPS:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    p, q, jacp, jacr = p.copy(), q.copy(), np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for a, b in spans:
        first, last = max(a - round(ease * FPS), 0), min(b + round(ease * FPS), len(p) - 1)
        n = last - first + 1
        weight = np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / max(round(ease * FPS), 1), 0, 1)
        weight = gaussian_filter1d(weight * weight * (3 - 2 * weight), 2, mode="nearest")
        weight[0] = weight[-1] = 0
        weight = weight.clip(0, 1)
        height = np.maximum(p[first : last + 1, 2], lowest)
        height = np.maximum(gaussian_filter1d(height, 4, mode="nearest"), lowest)
        goal, shift = [[None] * n, [None] * n], np.zeros((n, 2))
        for i in range(n):
            pose(first + i)
            for k in range(2):
                rot, x = d.xmat[ankles[k]].reshape(3, 3).copy(), d.xpos[ankles[k]].copy()
                pitch = np.arcsin(np.clip(-rot[2, 0], -1, 1))  # positive: toes down, heel up
                flat = Rotation.from_euler("z", np.arctan2(rot[1, 0], rot[0, 0])) * Rotation.from_euler("y", np.clip(pitch, 0, 0.6))
                rot = Slerp([0, 1], Rotation.from_matrix(np.stack((rot, flat.as_matrix()))))(weight[i]).as_matrix()
                g = geoms[k]  # height of the ankle at which the lowest point of the sole touches the floor
                local = (d.geom_xmat[g].reshape(3, 3).T @ d.xmat[ankles[k]].reshape(3, 3)).T
                offset = d.xmat[ankles[k]].reshape(3, 3).T @ (d.geom_xpos[g] - d.xpos[ankles[k]])
                bottom = ((soles[k] @ local.T + offset) @ rot[2]).min()
                x[2] = x[2] * (1 - weight[i]) - bottom * weight[i]
                goal[k][i] = x, rot
        root = p[first : last + 1].copy()
        root[:, 2] = root[:, 2] * (1 - weight) + height * weight
        solved = q[first : last + 1].copy()
        for _ in range(8):
            for i in range(n):
                d.qpos[:3] = root[i] + np.r_[shift[i], 0]
                d.qpos[3:7], d.qpos[adr] = Rotation.from_matrix(R[first + i]).as_quat()[[3, 0, 1, 2]], solved[i]
                for _ in range(25):
                    mujoco.mj_kinematics(m, d)
                    mujoco.mj_comPos(m, d)
                    error = 0.0
                    for k in range(2):
                        x, rot = goal[k][i]
                        E = rot @ d.xmat[ankles[k]].reshape(3, 3).T
                        e = np.r_[x - d.xpos[ankles[k]], 0.15 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])]
                        mujoco.mj_jacBody(m, d, jacp, jacr, ankles[k])
                        dofs = m.jnt_dofadr[joints[k]]
                        A = np.vstack((jacp[:, dofs], 0.3 * jacr[:, dofs]))
                        step = A.T @ np.linalg.solve(A @ A.T + 1e-4 * np.eye(6), e)
                        at = m.jnt_qposadr[joints[k]]
                        d.qpos[at] = np.clip(d.qpos[at] + np.clip(step, -0.2, 0.2), *(m.jnt_range[joints[k]] + [[0.05, -0.05]]).T)
                        error = max(error, np.linalg.norm(e[:3]))
                    if error < 1e-4:
                        break
                solved[i] = d.qpos[adr]
                mujoco.mj_comPos(m, d)
                middle = 0.5 * (goal[0][i][0][:2] + goal[1][i][0][:2])
                shift[i] += 0.7 * weight[i] * (middle - d.subtree_com[0][:2])
            shift = gaussian_filter1d(shift, 5, axis=0, mode="nearest") * np.minimum(weight * 4, 1)[:, None]
        root[:, :2] += shift
        smooth = gaussian_filter1d(solved, 1.5, axis=0, mode="nearest")
        mix = np.minimum(weight * 3, 1)[:, None]
        before = p[first : last + 1, 2].min()
        p[first : last + 1], q[first : last + 1] = root, solved * (1 - mix) + smooth * mix
        knee, slip = 1.0, 0.0
        for i in range(n):
            pose(first + i)
            knee = min(knee, *(d.xpos[k][2] for k in knees))
            slip = max(slip, *(np.linalg.norm(d.xpos[ankles[k]] - goal[k][i][0]) for k in range(2)))
        lines.append(
            f"{first / FPS:.1f}-{last / FPS:.1f} s: pelvis lowest {before:.2f} -> {p[first : last + 1, 2].min():.2f} m, knees at least {100 * knee:.0f} cm above the floor, "
            f"pelvis moved by up to {100 * np.linalg.norm(shift, axis=1).max():.0f} cm, feet within {100 * slip:.1f} cm of their place"
        )
    return p, R, q, lines
