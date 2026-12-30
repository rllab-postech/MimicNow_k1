"""What a K1 cannot do in a motion of a person, made possible (used by tools/prepare_k1.py).

bridge        a passage that the extraction got wrong becomes a smooth transition (--bridge)
limit_crouch  kneeling becomes a lunge on both feet (--lowest)
clear_floor   the body rolls on the floor and not through it (--clear-floor)
hop_motion    hops with a push-off, a ballistic flight and a landing (--lift)
limit_speed   moments that are too fast for the motors are slowed down (--speed-limit)
"""

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from scipy.spatial.transform import Rotation, Slerp

from k1_motion import FPS, make_states, split_states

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


def clear_floor(p, R, q, names, xml, ease=0.12):
    """Raise the robot, smoothly over ``ease`` [s], where a part other than the feet is below the floor. Returns the motion, and the most it was
    raised [m] and when [s]."""
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.worldbody.add_geom(name="the_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    m = spec.compile()
    d, floor = mujoco.MjData(m), m.geom("the_floor").id
    adr = [m.jnt_qposadr[m.joint(n).id] for n in names]
    parts = [g for g in range(m.ngeom) if g != floor and m.geom_contype[g] and "ankle" not in m.body(m.geom_bodyid[g]).name]
    need = np.zeros(len(p))
    for i in range(len(p)):
        d.qpos[:3], d.qpos[3:7], d.qpos[adr] = p[i], Rotation.from_matrix(R[i]).as_quat()[[3, 0, 1, 2]], q[i]
        mujoco.mj_kinematics(m, d)
        need[i] = max(0.0, -min(mujoco.mj_geomDistance(m, d, floor, g, 1.0, None) for g in parts))
    k = round(ease * FPS)
    up = gaussian_filter1d(maximum_filter1d(need, 2 * k + 1), k / 2, radius=k)  # never less than needed
    p = p.copy()
    p[:, 2] += up
    return p, R, q, (up.max(), up.argmax() / FPS)


def hop_motion(p, quat, q, joint_names, xml, height, hops, scale, crouch=0.03):
    """Hops a robot can do: push off from bent knees, fly on the ballistic parabola, absorb the landing.

    ``hops``: (centre [s], height [m]) from tools/video/measure_jumps.py, lowered by ``scale`` (a hop's take-off speed is limited by the
    K1's knee speed, 11.5 rad/s). Between hops the root dips with the landing and take-off speeds matched, from ``crouch`` below
    standing; the feet keep their ground poses and the leg joints are solved for them."""
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    adr = [m.jnt_qposadr[m.joint(n).id] for n in joint_names]
    t = np.arange(len(p)) / FPS
    lift, root, inside = np.zeros(len(p)), np.zeros(len(p)), np.zeros(len(p), bool)
    times = [(c, h * scale, np.sqrt(8 * h * scale / 9.81)) for c, h in hops]

    def ground(a, va, b, vb):
        """Cubic from height 0 at ``a`` (speed va) to 0 at ``b`` (speed vb)."""
        k = (t >= a) & (t <= b)
        s, T = (t[k] - a) / (b - a), b - a
        root[k] = T * va * (s**3 - 2 * s**2 + s) + T * vb * (s**3 - s**2)
        inside[k] = True

    lead = 0.4
    for i, (c, _, air) in enumerate(times):
        up, down, v = c - air / 2, c + air / 2, 9.81 * air / 2
        k = (t > up) & (t < down)
        lift[k] = root[k] = v * (t[k] - up) - 9.81 / 2 * (t[k] - up) ** 2
        inside[k] = True
        before = times[i - 1][0] + times[i - 1][2] / 2 if i else -np.inf
        after = times[i + 1][0] - times[i + 1][2] / 2 if i + 1 < len(times) else np.inf
        if up - before > 2 * lead:
            ground(up - lead, 0.0, up, v)
        else:
            ground(before, -9.81 * times[i - 1][2] / 2, up, v)
        if after - down > 2 * lead:
            ground(down, -v, down + lead, 0.0)
    blend = np.clip(gaussian_filter1d(inside.astype(float), 0.12 * FPS), 0, 1)
    root -= crouch * blend
    feet = [
        (
            m.body(f"{s}_ankle_roll_link").id,
            [m.joint(f"{s}_{j}_joint").id for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")],
        )
        for s in ("left", "right")
    ]
    p, q, worst = p.copy(), q.copy(), 0.0
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for i in np.flatnonzero(blend > 1e-3):
        d.qpos[:3], d.qpos[3:7], d.qpos[adr] = p[i], quat[i], q[i]
        mujoco.mj_kinematics(m, d)
        drop = height[i] * blend[i]  # the flattened hop the extraction left
        goal = [(d.xpos[b] + [0, 0, lift[i] - drop], d.xmat[b].reshape(3, 3).copy()) for b, _ in feet]
        p[i, 2] += root[i] - drop
        d.qpos[2] = p[i, 2]
        for _ in range(30):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            error = 0.0
            for (b, joints), (x, R) in zip(feet, goal):
                E = R @ d.xmat[b].reshape(3, 3).T
                e = np.r_[x - d.xpos[b], 0.3 * 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])]
                mujoco.mj_jacBody(m, d, jacp, jacr, b)
                dofs = m.jnt_dofadr[joints]
                A = np.vstack((jacp[:, dofs], 0.3 * jacr[:, dofs]))
                step = A.T @ np.linalg.solve(A @ A.T + 1e-5 * np.eye(6), e)
                a = m.jnt_qposadr[joints]
                d.qpos[a] = np.clip(d.qpos[a] + np.clip(step, -0.2, 0.2), *m.jnt_range[joints].T)
                error = max(error, np.linalg.norm(e[:3]))
            if error < 1e-4:
                break
        worst = max(worst, error)
        q[i] = d.qpos[adr]
    return p, q, lift, worst


def limit_speed(states, limits, share, catch_up=0.1, reach=0.03):
    """Slow the moments down in which a joint is faster than ``share`` of its motor's speed limit; poses do not change.

    All joints and the root slow down together, smoothly, so that feet on the floor stay where they are. Calmer moments run up to ``catch_up``
    faster until the motion is back in time, so that it stays with its music. Returns the states and the delay of every frame [s]."""
    n, (p, R, q) = len(states), split_states(states)
    allowed = share * np.ones(n)
    for _ in range(12):  # interpolation and smoothing cut corners: tighten where the result is still too fast
        fast = np.abs(np.diff(q, axis=0) * FPS / limits).max(1)
        fast = np.maximum(np.r_[fast, fast[-1]], np.r_[fast[0], fast])
        rate = np.minimum(allowed / np.maximum(fast, 1e-6), 1 + catch_up)
        width = int(reach * FPS)
        rate = gaussian_filter1d(minimum_filter1d(rate, 2 * width + 1, mode="nearest"), width / 2, mode="nearest")
        at, delay = [0.0], [0.0]
        while at[-1] < n - 1:
            now = at[-1]
            step = min(np.interp(now, np.arange(n), rate), 1 + min(delay[-1] / 1.0, catch_up))
            at.append(now + step)
            delay.append(max(delay[-1] + (1 - step) / FPS, 0.0))
        at[-1] = n - 1.0
        at, i = np.array(at), np.minimum(np.array(at).astype(int), n - 2)
        u = (at - i)[:, None]
        out = [p[i] * (1 - u) + p[i + 1] * u, Slerp(np.arange(n), Rotation.from_matrix(R))(at), q[i] * (1 - u) + q[i + 1] * u]
        ratio = np.abs(np.diff(out[2], axis=0) * FPS / limits).max(1)
        if ratio.max() <= share * 1.005:
            break
        for t in np.flatnonzero(ratio > share):
            a = int(at[t])
            allowed[max(a - 1, 0) : a + 3] = np.minimum(allowed[max(a - 1, 0) : a + 3], allowed[a] * share / ratio[t])
    p, quat, q = out[0], out[1].as_quat()[:, [3, 0, 1, 2]], out[2]
    return make_states(p, quat, q), np.array(delay)
