"""Move the arms of a K1 motion away from the trunk and the legs, just enough and smoothly (used by tools/prepare_k1.py).

Motions of people put hands on hips and swing arms close to the thighs; on the K1, whose hands are larger, they end up inside the body. Here only the
five joints of each arm change: the correction is as small and as smooth in time as possible, so that the arm still moves like the original.
"""

from concurrent.futures import ProcessPoolExecutor
import os

import mujoco
import numpy as np
from scipy.linalg import solveh_banded

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")
BODY = ("pelvis", "torso_link", *(f"{s}_{b}_link" for s in ("left", "right") for b in ("hip_pitch", "hip_roll", "hip_yaw", "knee")))
REACH, KEEP = 0.06, 4  # distances up to this are looked at [m]; closest pairs per frame that count


def contacts(job):
    """For every frame of a part: the KEEP smallest arm-body distances and their gradients by the arm's joints."""
    xml, names, side, p, quat, q = job
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    adr = [m.jnt_qposadr[m.joint(n).id] for n in names]
    ids = [m.joint(f"{side}_{j}_joint").id for j in ARM]
    geoms = lambda bodies: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in bodies and m.geom_contype[g]]  # noqa: E731
    guard = tuple(m.body(b).name for b in range(m.nbody) if m.body(b).name.startswith("guard_"))  # parts added to the trunk
    arm, body = geoms((f"{side}_elbow_link", f"{side}_wrist_roll_rubber_hand")), geoms(BODY + guard)
    gap, grad, line = np.full((len(q), KEEP), REACH), np.zeros((len(q), KEEP, 5)), np.zeros(6)
    for t in range(len(q)):
        d.qpos[:3], d.qpos[3:7], d.qpos[adr] = p[t], quat[t], q[t]
        mujoco.mj_kinematics(m, d)
        found = []
        for a in arm:
            for b in body:
                if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > REACH:
                    continue
                distance = mujoco.mj_geomDistance(m, d, a, b, REACH, line)
                away = line[:3] - line[3:]
                size = np.linalg.norm(away)
                if distance < REACH and size > 1e-6:
                    found.append((distance, away / size * np.sign(distance), line[:3].copy()))
        found.sort(key=lambda c: c[0])
        for k, (distance, away, point) in enumerate(found[:KEEP]):
            gap[t, k] = distance
            grad[t, k] = [away @ np.cross(d.xaxis[i], point - d.xanchor[i]) for i in ids]
    return gap, grad


def solve(shift, gap, grad, want, low, high, stiff, weight=3000.0):
    """Next correction (N, 5): small, smooth (``stiff``), and regaining the missing distances, linearized at ``shift``."""
    N = len(shift)
    want = want[:, None]
    need = want - gap + np.einsum("tkj,tj->tk", grad, shift)  # what grad . correction has to reach
    active = (want - gap > 0) * weight
    A = np.eye(5)[None] + np.einsum("tki,tkj,tk->tij", grad, grad, active)
    b = np.einsum("tkj,tk,tk->tj", grad, need, active)
    diagonal = np.arange(5)
    A[:-1, diagonal, diagonal] += stiff
    A[1:, diagonal, diagonal] += stiff
    band = np.zeros((6, 5 * N))
    for d in range(5):
        for i in range(5 - d):
            band[5 - d, i + d :: 5] = A[:, i, i + d]
    band[0, 5:] = -stiff
    new = solveh_banded(band, b.ravel()).reshape(N, 5)
    return np.clip(shift + np.clip(new - shift, -0.15, 0.15), low, high)


def clear_arms(p, quat, q, names, xml, want, limits, rounds=60, stiff=50.0, workers=None):
    """Joints with the arms at least ``want`` [m] away from the body where possible, and a line that says what happened."""
    want = np.broadcast_to(np.asarray(want, float), len(q))  # one distance, or one per frame
    q, workers = q.copy(), workers or max(min((os.cpu_count() or 2) // 3, 10), 1)
    cuts = np.linspace(0, len(q), 4 * workers + 1).astype(int)
    cuts = [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]
    report = []
    with ProcessPoolExecutor(workers) as pool:
        for side in ("left", "right"):
            columns = [names.index(f"{side}_{j}_joint") for j in ARM]
            start, shift, best, before = q[:, columns].copy(), np.zeros((len(q), 5)), None, None
            low, high = limits[0][columns] - start, limits[1][columns] - start
            for _ in range(rounds):
                q[:, columns] = start + shift
                parts = list(pool.map(contacts, [(xml, names, side, p[a:b], quat[a:b], q[a:b]) for a, b in cuts]))
                gap, grad = np.concatenate([x for x, _ in parts]), np.concatenate([x for _, x in parts])
                before = gap[:, 0].copy() if before is None else before
                score = np.maximum(want - gap[:, 0], 0).sum()
                if best is None or score < best[0]:
                    best = score, shift.copy(), gap[:, 0].copy()
                if (gap.min(1) > want - 0.003).all():
                    break
                shift = solve(shift, gap, grad, want, low, high, stiff)
            q[:, columns] = start + best[1]
            moved = np.degrees(np.abs(best[1]).max(1))
            report.append(
                f"{side} arm closest {100 * before.min():.1f} -> {100 * best[2].min():.1f} cm, inside the body {np.mean(before < 0):.1%} -> {np.mean(best[2] < 0):.1%} "
                f"of the time, moved in {np.mean(moved > 1):.0%} of the frames by up to {moved.max():.0f} deg"
            )
    return q, "; ".join(report)
