#!/usr/bin/env python3
"""Prepare the ROBOTIS AI Sapiens K1 Rev.3: robot assets, motion store and clip taxonomy.

    MIMICNOW_ROBOT=k1 .venv/bin/python tools/prepare_k1.py --ai-sapiens ../cyclo_lab/third_party/ai_sapiens \
        --motions data/k1_motions/dance1.npz data/k1_motions/dance2.npz

Input: a checkout of ROBOTIS-GIT/ai_sapiens, and robot-motion .npz files in the format of ROBOTIS-GIT/cyclo_lab
(source/cyclo_lab/data/motions/K1_rev3: named joints and bodies at 50 Hz, link poses in the world frame). Output:
  data/k1_description/mjcf/k1.xml, meshes/   the Rev.3 MJCF with its collision geometry only
  data/k1_description/collision_pairs.json   the body pairs that can collide (tools/fit_body_gaps.py)
  data/k1_usd/k1/                            the MJCF converted to USD (Isaac Sim MJCF importer)
  data/k1_motions/store/                     states.npy, library.json, as tools/prepare_bones_seed.py writes them
  configs/curricula/k1_categories.json       one group, one family per clip

Motions may also be headerless *_umr.csv files of ROBOTIS-GIT/UMR (root position [m], root quaternion xyzw, the 23 joint
angles [rad] in JOINT_NAMES order), at --csv-fps frames per second; they are resampled to 50 Hz (linear, SLERP for the root rotation).
For every motion the tool prints how far the feet go below and stay above the floor; --ground moves a CSV motion
vertically so that its feet rest on the floor, following a slow drift of the floor. Example, a store of its own:

    MIMICNOW_ROBOT=k1 .venv/bin/python tools/prepare_k1.py --motions clip_umr.csv --csv-fps 30 --ground \
        --store data/k1_motions/clip --taxonomy configs/curricula/k1_clip.json

Moments in which a joint moves faster than --speed-limit (80%) of what its motor can do are slowed down, so that the robot can follow. An existing
store is brought to the limit with its own folder as --motions and --store.

Velocities are central differences of the positions (one-sided at the ends), as for BONES-SEED; the velocities stored
in the .npz are used as a check only.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FPS = 50


def write_description(source, out):
    """The MJCF without visual geometry, motors, sensors and keyframes, and the collision meshes it needs."""
    mjcf = source / "ai_sapiens_description/mujoco/k1_rev3/k1.xml"
    tree = ET.parse(mjcf)
    root = tree.getroot()
    for parent in list(root.iter()):
        for geom in parent.findall("geom"):
            if geom.get("class") == "visual":
                parent.remove(geom)
    for tag in ("actuator", "sensor", "keyframe"):  # the joint drives are mimicnow/robot.py's
        for item in root.findall(tag):
            root.remove(item)
    used = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
    asset, compiler = root.find("asset"), root.find("compiler")
    mesh_dir = (mjcf.parent / compiler.get("meshdir")).resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "mjcf").mkdir(parents=True)
    for item in list(asset):
        if item.tag != "mesh" or item.get("name") not in used:
            asset.remove(item)
            continue
        target = out / "meshes" / item.get("file")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(mesh_dir / item.get("file"), target)
    compiler.set("meshdir", "../meshes")
    tree.write(out / "mjcf/k1.xml")
    shutil.copyfile(source / "LICENSE", out / "LICENSE")


def write_collision_pairs(xml, out):
    """Pairs of collidable bodies, except joint-connected ones (bodies without a joint count as their parent link)."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(xml))
    link = lambda b: int(m.body_weldid[b])  # noqa: E731
    bodies = sorted({int(m.geom_bodyid[g]) for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]})
    pairs = []
    for i, a in enumerate(bodies):
        for b in bodies[i + 1 :]:
            la, lb = link(a), link(b)
            if la == lb or link(m.body_parentid[la]) == lb or link(m.body_parentid[lb]) == la:
                continue
            pairs.append([m.body(a).name, m.body(b).name])
    out.write_text(
        json.dumps({"description": "Body pairs of the K1 Rev.3 the simulator lets collide", "pairs": pairs}, indent=1)
        + "\n"
    )
    return len(pairs)


def write_usd(xml, out):
    from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg

    if out.exists():
        shutil.rmtree(out)
    converter = MjcfConverter(
        MjcfConverterCfg(
            asset_path=str(xml), usd_dir=str(out), self_collision=True, force_usd_conversion=True, robot_type="Humanoid"
        )
    )
    return converter.usd_path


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


def angular_velocity(q):
    """World angular velocity of a unit quaternion track, by central differences of the rotation."""
    lo, hi = np.maximum(np.arange(len(q)) - 1, 0), np.minimum(np.arange(len(q)) + 1, len(q) - 1)
    d = quat_mul(q[hi], q[lo] * np.array([1.0, -1.0, -1.0, -1.0]))
    d = d * np.where(d[:, :1] < 0, -1.0, 1.0)
    s = np.linalg.norm(d[:, 1:], axis=1, keepdims=True)
    angle = 2 * np.arctan2(s, d[:, :1])
    return d[:, 1:] / np.maximum(s, 1e-12) * angle * (FPS / (hi - lo))[:, None]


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
    return (
        p[i] * (1 - u) + p[i + 1] * u,
        rot / np.linalg.norm(rot, axis=1, keepdims=True),
        q[i] * (1 - u) + q[i + 1] * u,
    )


def foot_heights(p, quat, q, joint_names, xml):
    """Lowest point of the two feet's collision geometry in every frame [m]."""
    import mujoco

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


def smooth_track(x, cutoff):
    """Zero-phase low-pass (Butterworth, 2nd order, both ways) of a 50 Hz track."""
    from scipy.signal import butter, filtfilt

    return filtfilt(*butter(2, cutoff / (FPS / 2)), x, axis=0) if len(x) > 12 else x


def floor_height(height, flight=0.8):
    """Floor under the feet: their lowest point within ``flight`` seconds, smoothed. Extraction from video lets the floor drift by
    many cm; a hop is over within this time and stays a hop, a longer gap below the feet is drift."""
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d

    size = min(int(flight * FPS), len(height)) | 1
    return gaussian_filter1d(minimum_filter1d(height, size, mode="nearest"), 0.2 * FPS, mode="nearest")


def hop_motion(p, quat, q, joint_names, xml, height, hops, scale, crouch=0.03):
    """Hops a robot can do: push off from bent knees, fly on the ballistic parabola, absorb the landing.

    ``hops``: (centre [s], height [m]) from tools/video/measure_jumps.py, lowered by ``scale`` (a hop's take-off speed is limited by the
    K1's knee speed, 11.5 rad/s). Between hops the root dips with the landing and take-off speeds matched, from ``crouch`` below
    standing; the feet keep their ground poses and the leg joints are solved for them."""
    import mujoco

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
    from scipy.ndimage import gaussian_filter1d

    blend = np.clip(gaussian_filter1d(inside.astype(float), 0.12 * FPS), 0, 1)
    root -= crouch * blend
    feet = [
        (
            m.body(f"{s}_ankle_roll_link").id,
            [
                m.joint(f"{s}_{j}_joint").id
                for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
            ],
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
                e = np.r_[
                    x - d.xpos[b], 0.3 * 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
                ]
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
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d

    J, n = len(limits), len(states)
    p, R, q = states[:, :3].astype(np.float64), states[:, 3:12].reshape(-1, 3, 3).astype(np.float64), states[:, 18 : 18 + J].astype(np.float64)
    from scipy.spatial.transform import Rotation, Slerp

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
    quat = quat * np.cumprod(np.where(np.r_[1.0, (quat[1:] * quat[:-1]).sum(1)] < 0, -1.0, 1.0))[:, None]
    v, qd, w = np.gradient(p, 1 / FPS, axis=0), np.gradient(q, 1 / FPS, axis=0), angular_velocity(quat)
    return np.concatenate((p, quat_to_mat(quat), v, w, q, qd), 1).astype(np.float32), np.array(delay)


def load_csv(path, joint_names, fps, ground, xml, limits, cutoff=0.0, lift=None, hop_scale=0.7, flight=0.8):
    x = np.loadtxt(path, delimiter=",", ndmin=2)
    if x.shape[1] != 7 + len(joint_names) or not np.isfinite(x).all():
        raise ValueError(f"{path}: expected {7 + len(joint_names)} finite columns, got {x.shape[1]}")
    norm = np.linalg.norm(x[:, 3:7], axis=1, keepdims=True)
    if np.abs(norm - 1).max() > 0.01:
        raise ValueError(f"{path}: columns 4-7 are not unit quaternions")
    p, quat, q = resample(x[:, :3], (x[:, 3:7] / norm)[:, [3, 0, 1, 2]], x[:, 7:], fps)
    if cutoff:
        quat = quat * np.cumprod(np.where(np.r_[1.0, (quat[1:] * quat[:-1]).sum(1)] < 0, -1.0, 1.0))[:, None]
        p, quat, q = smooth_track(p, cutoff), smooth_track(quat, cutoff), smooth_track(q, cutoff)
        quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    outside = np.maximum(limits[0] - q, q - limits[1]).max()
    q = np.clip(q, *limits)
    height = foot_heights(p, quat, q, joint_names, xml)
    if ground:
        shift = floor_height(height, flight)
        p[:, 2] -= shift
        height = height - shift
        if lift is not None:  # hops measured in the video (tools/video/measure_jumps.py)
            hops = np.load(lift)["hops"]
            p, q, up, error = hop_motion(p, quat, q, joint_names, xml, height, hops, hop_scale)
            height = foot_heights(p, quat, q, joint_names, xml)
            print(
                f"{path.stem}: {len(hops)} hops of up to {100 * up.max():.1f} cm; leg solution within {1e3 * error:.1f} mm"
            )
        print(f"{path.stem}: moved vertically by {-100 * shift.max():+.1f} to {-100 * shift.min():+.1f} cm")
    v, qd, w = np.gradient(p, 1 / FPS, axis=0), np.gradient(q, 1 / FPS, axis=0), angular_velocity(quat)
    print(
        f"{path.stem}: {len(x)} frames at {fps:g} fps -> {len(p)} at {FPS}; feet from {100 * height.min():.1f} to "
        f"{100 * height.max():.1f} cm above the floor (median {100 * np.median(height):.1f}); joints up to "
        f"{max(outside, 0.0):.3f} rad outside their limits (clipped); peak joint speed {np.abs(qd).max():.1f} rad/s"
    )
    return np.concatenate((p, quat_to_mat(quat), v, w, q, qd), 1).astype(np.float32), len(x)


def load_motion(path, joint_names):
    z = np.load(path, allow_pickle=False)
    if int(z["fps"][0]) != FPS:
        raise ValueError(
            f"{path}: {z['fps'][0]} fps, need {FPS} (cyclo_lab scripts/tools/motion/csv_to_npz.py --output_fps 50)"
        )
    names, bodies, order = (
        [str(n) for n in z["joint_names"]],
        [str(n) for n in z["body_names"]],
        str(z["quaternion_order"]),
    )
    if sorted(names) != sorted(joint_names):
        raise ValueError(f"{path}: joints differ from the K1's: {sorted(set(names) ^ set(joint_names))}")
    if order not in ("wxyz", "xyzw"):
        raise ValueError(f"{path}: quaternion order {order!r}")
    q = z["joint_pos"].astype(np.float64)[:, [names.index(n) for n in joint_names]]
    pelvis = bodies.index("pelvis")
    p = z["body_pos_w"].astype(np.float64)[:, pelvis]
    quat = z["body_quat_w"].astype(np.float64)[:, pelvis]
    if order == "xyzw":
        quat = quat[:, [3, 0, 1, 2]]
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    v, qd, w = np.gradient(p, 1 / FPS, axis=0), np.gradient(q, 1 / FPS, axis=0), angular_velocity(quat)
    stored = {
        "root v": (v, z["body_lin_vel_w"][:, pelvis]),
        "root w": (w, z["body_ang_vel_w"][:, pelvis]),
        "joint v": (qd, z["joint_vel"][:, [names.index(n) for n in joint_names]]),
    }
    report = {k: float(np.sqrt(np.mean((a - b) ** 2))) for k, (a, b) in stored.items()}
    states = np.concatenate((p, quat_to_mat(quat), v, w, q, qd), 1).astype(np.float32)
    if not np.isfinite(states).all():
        raise ValueError(f"{path}: non-finite values")
    return states, report, {b: z["body_pos_w"][:, i] for i, b in enumerate(bodies)}


def check_kinematics(states, body_tracks):
    """Largest distance between the store's forward kinematics and the body positions of the .npz [m]."""
    import torch
    from mimicnow.kinematics import RobotKinematics
    from mimicnow.robot import NUM_JOINTS, TRACKED_BODIES

    s = torch.from_numpy(states)
    J = NUM_JOINTS
    P = (
        RobotKinematics("cpu")
        .forward(s[:, :3], s[:, 3:12].reshape(-1, 3, 3), s[:, 12:15], s[:, 15:18], s[:, 18 : 18 + J], s[:, 18 + J :])[0]
        .numpy()
    )
    reference = np.stack([body_tracks[b] for b in TRACKED_BODIES], 1)
    return float(np.linalg.norm(P - reference, axis=-1).max())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ai-sapiens", help="Checkout of ROBOTIS-GIT/ai_sapiens (omit to keep the prepared assets)")
    p.add_argument("--motions", nargs="+", required=True, help=".npz or .csv motions, or the folder of an existing store")
    p.add_argument("--bridge", nargs="+", metavar="START:END", help="Replace these passages [s] by smooth transitions: moments the extraction got wrong")
    p.add_argument("--lowest", type=float, help="Keep the pelvis above this height [m], both feet on the floor; 0.6 turns kneeling into a lunge")
    p.add_argument(
        "--arm-gap",
        type=float,
        help="Keep hands and forearms this far from the trunk and the legs [m]; default 0.025 for motions from videos (.csv), 0 (off) for .npz",
    )
    p.add_argument(
        "--speed-limit",
        type=float,
        default=0.8,
        help="Slow down moments in which a joint is faster than this share of its motor's limit (0: off)",
    )
    p.add_argument("--csv-fps", type=float, default=30.0, help="Frame rate of the .csv motions (printed by UMR)")
    p.add_argument("--ground", action="store_true", help="Put the feet of the .csv motions on the floor")
    p.add_argument("--smooth-hz", type=float, default=0.0, help="Low-pass the .csv motions at this frequency (0: off)")
    p.add_argument(
        "--flight",
        type=float,
        default=0.8,
        help="--ground: both feet are never off the floor for longer [s]; 0.3 for a dance without jumps",
    )
    p.add_argument("--lift", help="Hop heights of the (single) .csv motion, from tools/video/measure_jumps.py")
    p.add_argument("--hop-scale", type=float, default=0.7, help="Share of the measured hop height to ask of the robot")
    p.add_argument(
        "--split", type=float, default=0.0, help="Cut the motions into clips of this many seconds, for training"
    )
    p.add_argument("--store", default=str(ROOT / "data/k1_motions/store"))
    p.add_argument("--taxonomy", default=str(ROOT / "configs/curricula/k1_categories.json"))
    args = p.parse_args()
    if os.environ.get("MIMICNOW_ROBOT") != "k1":
        p.error("Set MIMICNOW_ROBOT=k1")
    from mimicnow.robot import DATA_DIR, DESCRIPTION_DIR, JOINT_NAMES, MJCF_PATH, USD_PATH, motor_of

    if args.ai_sapiens:
        write_description(Path(args.ai_sapiens).resolve(), Path(DESCRIPTION_DIR))
        print(
            "collidable body pairs:",
            write_collision_pairs(Path(MJCF_PATH), Path(DESCRIPTION_DIR) / "collision_pairs.json"),
        )
        usd = write_usd(Path(MJCF_PATH), Path(DATA_DIR) / "k1_usd")
        if Path(usd).resolve() != Path(USD_PATH).resolve():
            raise RuntimeError(f"USD written to {usd}, expected {USD_PATH}")
        print("USD:", usd)

    sources = []
    for path in map(Path, args.motions):
        if path.is_dir():  # motions of a store, before any speed limit
            old = json.loads((path / "library.json").read_text())
            args.bridge, args.lowest = args.bridge or old.get("bridge"), args.lowest or old.get("lowest")  # repairs made earlier
            kept = path / "states_before_speed_limit.npy"
            x = np.load(kept if old.get("speed_limit") and kept.exists() else path / "states.npy")
            for c in old["motions"]:
                first, count = c.get("first_row_before", c["first_row"]), c.get("frames_before", c["resampled_frames"])
                sources.append((c["name"], c["source"], c["source_sha256"], c["source_frames"], x[first : first + count]))
        else:
            sources.append((path.stem, path.name, hashlib.sha256(path.read_bytes()).hexdigest(), None, path))
    clips, parts, before, row = [], [], [], 0
    speed = np.array([motor_of(n)[1] for n in JOINT_NAMES])
    for name, source, digest, source_frames, path in sources:
        if isinstance(path, np.ndarray):
            states = path
        elif path.suffix == ".csv":
            from mimicnow.kinematics import RobotKinematics

            kin = RobotKinematics("cpu")
            limits = kin.q_lo.double().numpy(), kin.q_hi.double().numpy()
            states, source_frames = load_csv(
                path,
                JOINT_NAMES,
                args.csv_fps,
                args.ground,
                MJCF_PATH,
                limits,
                args.smooth_hz,
                args.lift,
                args.hop_scale,
                args.flight,
            )
        else:
            states, report, tracks = load_motion(path, JOINT_NAMES)
            source_frames, error = len(states), check_kinematics(states, tracks)
            print(
                f"{path.stem}: {len(states)} frames; FK vs file {1e3 * error:.2f} mm (max); velocity RMS difference {report}"
            )
            if error > 0.005:
                raise ValueError(f"{path}: the K1 Rev.3 kinematics do not reproduce the file's body positions")
        clip = {"name": name, "source": source, "source_sha256": digest, "source_frames": source_frames}
        clip |= {"first_row_before": sum(map(len, before)), "frames_before": len(states)}
        before.append(states)
        if args.bridge or args.lowest:
            from repair_motion import bridge, limit_crouch
            from scipy.spatial.transform import Rotation

            x, J = states.astype(np.float64), len(speed)
            p_, R, q = x[:, :3], x[:, 3:12].reshape(-1, 3, 3), x[:, 18 : 18 + J]
            for passage in args.bridge or []:
                p_, R, q = bridge(p_, R, q, *map(float, passage.split(":")))
                print(f"{name}: {passage} s replaced by a transition")
            if args.lowest:
                p_, R, q, lines = limit_crouch(p_, R, q, JOINT_NAMES, MJCF_PATH, args.lowest)
                print("".join(f"{name}: {line}\n" for line in lines), end="")
            quat = Rotation.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]
            v, w, qd = np.gradient(p_, 1 / FPS, axis=0), angular_velocity(quat), np.gradient(q, 1 / FPS, axis=0)
            states = np.concatenate((p_, R.reshape(-1, 9), v, w, q, qd), 1).astype(np.float32)
        if states[:, 2].min() < 0.5:
            print(f"{name}: CAUTION, the pelvis goes down to {states[:, 2].min():.2f} m at {states[:, 2].argmin() / FPS:.1f} s: kneeling is hard on the robot, try --lowest 0.6")
        gap = args.arm_gap if args.arm_gap is not None else 0.025 if source.endswith(".csv") else 0.0
        clip["arm_gap"] = gap
        if gap:
            from clear_arms import clear_arms
            from mimicnow.kinematics import RobotKinematics
            from scipy.spatial.transform import Rotation

            kin, J = RobotKinematics("cpu"), len(speed)
            limits = kin.q_lo.double().numpy(), kin.q_hi.double().numpy()
            x = states.astype(np.float64)
            quat = Rotation.from_matrix(x[:, 3:12].reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]]
            q, line = clear_arms(x[:, :3], quat, x[:, 18 : 18 + J], JOINT_NAMES, MJCF_PATH, gap, limits)
            states = np.concatenate((x[:, :18], q, np.gradient(q, 1 / FPS, axis=0)), 1).astype(np.float32)
            print(f"{name}: {line}")
        if args.speed_limit:
            peak = np.abs(np.diff(states[:, 18 : 18 + len(speed)], axis=0) * FPS / speed)
            states, delay = limit_speed(states, speed, args.speed_limit)
            after = np.abs(np.diff(states[:, 18 : 18 + len(speed)], axis=0) * FPS / speed)
            print(
                f"{name}: fastest joint {JOINT_NAMES[peak.max(0).argmax()]} at {peak.max():.0%} of its motor's limit, now {after.max():.0%}; "
                f"slower moments put it up to {delay.max():.2f} s behind the original, {len(states) / FPS:.1f} s long (was {len(before[-1]) / FPS:.1f})"
            )
        clips.append(clip | {"resampled_frames": len(states), "first_row": row, "last_row": row + len(states) - 1})
        parts.append(states)
        row += len(states)
    if (
        args.split
    ):  # the parts only: they overlap by 2 s, so no moment is seen only next to a clip's end, where the goal stops
        size, step, whole = round(args.split * FPS), round((args.split - 2) * FPS), list(zip(clips, parts))
        clips, parts, row = [], [], 0
        for clip, states in whole:
            starts = list(range(0, max(len(states) - 2 * FPS, 1), step))
            for k, s in enumerate(starts):
                x = states[s : s + size] if k + 1 < len(starts) else states[s:]
                clips.append(
                    clip
                    | {
                        "name": f"{clip['name']}_{k:03d}",
                        "resampled_frames": len(x),
                        "first_row": row,
                        "last_row": row + len(x) - 1,
                        "start_in_source": s / FPS,
                    }
                )
                parts.append(x)
                row += len(x)
    if len({c["name"] for c in clips}) != len(clips):
        raise ValueError("Clip names must be unique")
    store = Path(args.store)
    store.mkdir(parents=True, exist_ok=True)
    np.save(store / "states.npy", np.concatenate(parts))
    if args.speed_limit and not args.split:
        np.save(store / "states_before_speed_limit.npy", np.concatenate(before))
    library = {
        "robot": "k1",
        "num_frames": row,
        "speed_limit": args.speed_limit,
        "arm_gap": clips[0]["arm_gap"],
        "bridge": args.bridge,
        "lowest": args.lowest,
        "states_sha256": hashlib.sha256((store / "states.npy").read_bytes()).hexdigest(),
        "motions": clips,
    }
    (store / "library.json").write_text(json.dumps(library, indent=1) + "\n")
    names = [c["name"] for c in clips]
    taxonomy = {
        "format": "bones_categories_v1",
        "motion_count": len(names),
        "motion_names_sha256": hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest(),
        "groups": [{"id": 0, "package": "k1", "category": "motions"}],
        "families": [{"id": i, "group_id": 0, "content_name": n} for i, n in enumerate(names)],
        "clip_group_ids": [0] * len(names),
        "clip_family_ids": list(range(len(names))),
    }
    Path(args.taxonomy).parent.mkdir(parents=True, exist_ok=True)
    Path(args.taxonomy).write_text(json.dumps(taxonomy, indent=2) + "\n")
    print(f"store: {len(names)} clips, {row} frames in {store}")


if __name__ == "__main__":
    main()
