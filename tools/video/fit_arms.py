#!/usr/bin/env python3
"""Re-solve the arms of a retargeted K1 motion from the person's arm directions.

    .venv/bin/python tools/video/fit_arms.py soma.npz in_umr.csv out_umr.csv

soma-retargeter's K1 profile matches hand positions with the Unitree G1's proportions; on the K1's longer reach the elbows stay bent by
40-50 deg and the upper arms stand off although the person's arms hang straight. Here root, waist and legs are kept and both arms
(shoulder pitch / roll / yaw, elbow, wrist roll) are solved over the whole motion at once: the upper arm and the forearm point where the
person's do, the hand keeps the retargeted palm direction, and the joints move smoothly (which also decides the free rotations of a
straight or sideways arm). Where an arm would come closer than ``--gap`` to the trunk or a leg it is pushed away, just enough.
``--elbow-bias``: GEM-X shows straight arms with about this bend [deg]; it is removed from small bends and fades out for large ones.
"""

import argparse
import os
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.linalg import solveh_banded

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["MIMICNOW_ROBOT"] = "k1"
from mimicnow.robot import JOINT_NAMES, MJCF_PATH  # noqa: E402

TO_ROBOT = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])  # SOMA (Y up, facing Z) -> robot world (Z up, facing X)
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")
AXES = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]])
BODY = (
    "pelvis",
    "torso_link",
    *(f"{s}_{b}_link" for s in ("left", "right") for b in ("hip_pitch", "hip_roll", "hip_yaw", "knee")),
)
CONTACT = 2000.0  # weight of a missing metre of distance, squared, against the directions
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)  # noqa: E731


def rotation(axis, angle):
    """Rotation matrices (N, 3, 3) about a fixed axis (3) or one axis per row (N, 3)."""
    axis = np.broadcast_to(axis, (len(angle), 3))
    x, y, z = axis.T
    o = np.zeros_like(x)
    K = np.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(-1, 3, 3)
    return np.eye(3) + np.sin(angle)[:, None, None] * K + (1 - np.cos(angle))[:, None, None] * (K @ K)


def chain(q):
    """Upper-arm, forearm and hand-side directions in the torso frame, with their Jacobians."""
    R, axes = np.broadcast_to(np.eye(3), (len(q), 3, 3)), []
    frames = []
    for j in range(5):
        axes.append(R @ AXES[j])
        R = R @ rotation(AXES[j], q[:, j])
        frames.append(R)
    v = np.stack((-frames[2][:, :, 2], frames[3][:, :, 0], frames[4][:, :, 1]), 1)  # (N, 3 vectors, 3)
    Jac = np.zeros((len(q), 3, 3, 5))
    for k, last in enumerate((2, 3, 4)):
        for j in range(last + 1):
            Jac[:, k, :, j] = np.cross(axes[j], v[:, k])
    return v, Jac


def solve(q0, target, weight, limits, smooth, prior, fast, contacts=None, steps=8):
    """Gauss-Newton over the whole track: directions, smoothness (much stiffer above ``fast`` rad per frame), a weak pull of the
    two roll joints to zero, and ``contacts`` = (linearization point, gradients (N, C, 5), distances to regain (N, C))."""
    q, N = q0.copy(), len(q0)
    neutral = np.array([0.0, 0.0, prior, 0.0, prior])
    for _ in range(steps):
        v, Jac = chain(q)
        r = (target - v) * weight[None, :, None]
        A = np.einsum("nkcj,nkci,k->nji", Jac, Jac, weight**2)
        b = np.einsum("nkcj,nkc,k->nj", Jac, r, weight) - neutral * q
        if contacts is not None:
            at, G, need = contacts
            left = np.maximum(need - np.einsum("ncj,nj->nc", G, q - at), 0)
            active = np.where((need > 0) & (left > -1e-3), CONTACT, 0.0)
            A += np.einsum("ncj,nci,nc->nji", G, G, active * (left > 0))
            b += np.einsum("ncj,nc,nc->nj", G, left, active)
        D = np.diff(q, axis=0)
        w = smooth * (1 + (D / fast) ** 4).clip(max=1e4)
        b[:-1] += w * D
        b[1:] -= w * D
        A = A + np.diag(neutral)[None] + 1e-4 * np.eye(5)
        diagonal = np.arange(5)
        A[:-1, diagonal, diagonal] += w
        A[1:, diagonal, diagonal] += w
        band = np.zeros((6, 5 * N))  # upper banded storage: blocks on the diagonal, -w five columns away
        for d in range(5):
            for i in range(5 - d):
                band[5 - d, i + d :: 5] = A[:, i, i + d]
        band[0, 5:] = -w.ravel()
        dq = solveh_banded(band, b.ravel()).reshape(N, 5)
        q = np.clip(q + np.clip(dq, -0.3, 0.3), *limits)
        if np.abs(dq).max() < 1e-3:
            break
    return q


def remove_bias(u, f, bias):
    """Forearm direction with the extraction's constant elbow bend taken off."""
    phi = np.arccos(np.clip((u * f).sum(-1), -1, 1))
    new = np.maximum(phi - np.radians(bias) * np.exp(-((phi / np.radians(60)) ** 2)), 0)
    side = unit(f - (f * u).sum(-1, keepdims=True) * u)
    return np.cos(new)[:, None] * u + np.sin(new)[:, None] * side


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("soma"), p.add_argument("input"), p.add_argument("output")
    p.add_argument("--smooth", type=float, default=0.2)
    p.add_argument(
        "--fast", type=float, default=8.0, help="Joint speed [rad/s] above which the smoothness term stiffens"
    )
    p.add_argument("--rounds", type=int, default=25, help="Rounds of the collision correction")
    p.add_argument("--prior", type=float, default=0.002)
    p.add_argument("--hand", type=float, default=0.3, help="Weight of the palm direction (arm directions: 1)")
    p.add_argument("--elbow-bias", type=float, default=15.0)
    p.add_argument(
        "--gap", type=float, default=0.01, help="Smallest distance [m] between an arm and the trunk or a leg"
    )
    args = p.parse_args()
    z, x = np.load(args.soma, allow_pickle=False), np.loadtxt(args.input, delimiter=",")
    names, P = [str(n) for n in z["names"]], z["transforms"][..., :3, 3].astype(np.float64) @ TO_ROBOT.T
    joint = lambda n: P[:, names.index(n)]  # noqa: E731
    if len(P) != len(x):
        raise SystemExit(f"{len(P)} SOMA frames, {len(x)} robot frames")
    m = mujoco.MjModel.from_xml_path(MJCF_PATH)
    d = mujoco.MjData(m)
    adr = [m.jnt_qposadr[m.joint(n).id] for n in JOINT_NAMES]
    geoms = lambda bodies: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in bodies and m.geom_contype[g]]  # noqa: E731
    trunk = geoms(BODY)

    def forward(t):
        d.qpos[:3], d.qpos[3:7], d.qpos[adr] = x[t, :3], x[t, [6, 3, 4, 5]], x[t, 7:]
        mujoco.mj_kinematics(m, d)

    torso, palm, pelvis = np.empty((len(x), 3, 3)), {}, np.empty((len(x), 3))
    for s in ("left", "right"):
        palm[s] = np.empty((len(x), 3))
    for t in range(len(x)):
        forward(t)
        torso[t] = d.body("torso_link").xmat.reshape(3, 3)
        pelvis[t] = d.body("pelvis").xmat.reshape(3, 3)[:, 1]
        for s in palm:
            palm[s][t] = d.body(f"{s}_wrist_roll_rubber_hand").xmat.reshape(3, 3)[:, 1]
    lateral = unit((joint("LeftLeg") - joint("RightLeg")) * [1, 1, 0])
    side_ = unit(pelvis * [1, 1, 0])
    turn = np.degrees(np.arctan2(lateral[:, 0] * side_[:, 1] - lateral[:, 1] * side_[:, 0], (lateral * side_).sum(1)))
    quarter = (
        round(np.degrees(np.angle(np.exp(1j * np.radians(turn)).mean())) / 90) * 90
    )  # the two worlds differ by quarter turns
    off = np.abs((turn - quarter + 180) % 360 - 180)
    print(f"robot world turned by {quarter} deg; pelvis headings then differ by {np.median(off):.1f} deg (median)")
    if np.median(off) > 10:
        raise SystemExit("The robot's pelvis does not follow the person's: coordinate frames differ")
    P = P @ rotation(np.array([0.0, 0, 1]), np.radians([quarter]))[0].T
    local = lambda v: np.einsum("nji,nj->ni", torso, v)  # noqa: E731
    for s, S in (("left", "Left"), ("right", "Right")):
        u = local(unit(joint(S + "ForeArm") - joint(S + "Arm")))
        f = remove_bias(u, local(unit(joint(S + "Hand") - joint(S + "ForeArm"))), args.elbow_bias)
        h = local(palm[s])
        columns = [7 + JOINT_NAMES.index(f"{s}_{j}_joint") for j in ARM]
        ids = [m.joint(f"{s}_{j}_joint").id for j in ARM]
        limits = m.jnt_range[ids].T + np.array([[0.01], [-0.01]])
        arm = geoms((f"{s}_elbow_link", f"{s}_wrist_roll_rubber_hand"))
        reach = {g: m.geom_rbound[g] for g in arm + trunk}
        target, weight = np.stack((u, f, h), 1), np.array([1.0, 1.0, args.hand])
        fast = args.fast / float(z["fps"])
        x[:, columns] = solve(x[:, columns], target, weight, limits, args.smooth, args.prior, fast, steps=40)
        history = []
        for _ in range(args.rounds):
            at, G, need, gap = x[:, columns].copy(), np.zeros((len(x), 3, 5)), np.zeros((len(x), 3)), np.empty(len(x))
            for t in range(len(x)):
                forward(t)
                found, line = [], np.zeros(6)
                for a in arm:
                    for b in trunk:
                        if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - reach[a] - reach[b] > 0.03:
                            continue
                        distance = mujoco.mj_geomDistance(m, d, a, b, 0.03, line)
                        away = line[:3] - line[3:]
                        if distance < 0.03 and np.linalg.norm(away) > 1e-6:
                            found.append((distance, away / np.linalg.norm(away) * np.sign(distance), line[:3].copy()))
                found.sort(key=lambda c: c[0])
                gap[t] = found[0][0] if found else 0.03
                for k, (distance, away, point) in enumerate(found[:3]):
                    need[t, k] = args.gap - distance
                    G[t, k] = [away @ np.cross(d.xaxis[i], point - d.xanchor[i]) for i in ids]
            history.append(gap.min())
            if gap.min() > args.gap - 0.004:
                break
            x[:, columns] = solve(at, target, weight, limits, args.smooth, args.prior, fast, (at, G, need))
        v, _ = chain(x[:, columns])
        error = np.degrees(np.arccos(np.clip((v[:, :2] * np.stack((u, f), 1)).sum(-1), -1, 1)))
        speed = np.abs(np.diff(x[:, columns], axis=0)).max() * float(z["fps"])
        print(
            f"{s} arm: direction error median {np.median(error):.1f}, 95% {np.percentile(error, 95):.1f} deg; closest to the "
            f"body {100 * gap.min():.1f} cm (below 0 in {np.mean(gap < 0):.1%} of the frames, {len(history)} rounds); peak joint speed {speed:.1f} rad/s"
        )
    np.savetxt(args.output, x, delimiter=",", fmt="%.9f")


if __name__ == "__main__":
    main()
