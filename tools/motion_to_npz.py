#!/usr/bin/env python3
"""Motion store -> the .npz (training) and .csv (robot) motion files of ROBOTIS-GIT/cyclo_lab, one pair per motion.

    .venv/bin/python tools/motion_to_npz.py data/k1_motions/my_dance --out-dir my_dance_files

With them a motion made here can be trained with ROBOTIS's own methods (BeyondMimic, SuperMimic, BlinkMimic) as well. The .npz has the layout of
cyclo_lab's K1_rev3 motions: 50 Hz, the same order of joints and bodies as Dance1, link poses and angular velocities in the world frame, linear
velocities of the links' mass centres, quaternions xyzw. The .csv has the joint order of the robot.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
FPS = 50


def angular_velocity(R):
    """World angular velocity (N, ..., 3) of rotation matrices (N, ..., 3, 3), central differences."""
    lo, hi = np.maximum(np.arange(len(R)) - 1, 0), np.minimum(np.arange(len(R)) + 1, len(R) - 1)
    d = Rotation.from_matrix((R[hi] @ np.swapaxes(R[lo], -1, -2)).reshape(-1, 3, 3)).as_rotvec().reshape(*R.shape[:-2], 3)
    return d * (FPS / (hi - lo)).reshape(-1, *[1] * (d.ndim - 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("store", help="Folder with states.npy and library.json")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    m = mujoco.MjModel.from_xml_path(str(ROOT / "data/k1_description/mjcf/k1.xml"))
    d = mujoco.MjData(m)
    joints = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    layout = np.load(ROOT / "data/k1_dances/dance1.npz")
    order, bodies = [joints.index(str(n)) for n in layout["joint_names"]], [str(n) for n in layout["body_names"]]
    ids = [m.body(n).id for n in bodies]
    J, out = len(joints), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    states, row = np.load(Path(args.store) / "states.npy").astype(np.float64), 0
    for clip in json.loads((Path(args.store) / "library.json").read_text())["motions"]:
        x, row = states[row : row + clip["resampled_frames"]], row + clip["resampled_frames"]
        p_, quat, q = x[:, :3], Rotation.from_matrix(x[:, 3:12].reshape(-1, 3, 3)).as_quat(), x[:, 18 : 18 + J]
        quat *= np.cumprod(np.where(np.r_[1.0, (quat[1:] * quat[:-1]).sum(1)] < 0, -1.0, 1.0))[:, None]
        P, R = np.empty((len(x), len(bodies), 3)), np.empty((len(x), len(bodies), 3, 3))
        for t in range(len(x)):
            d.qpos[:3], d.qpos[3:7], d.qpos[7:] = p_[t], quat[t][[3, 0, 1, 2]], q[t]
            mujoco.mj_kinematics(m, d)
            P[t], R[t] = d.xpos[ids], d.xmat[ids].reshape(-1, 3, 3)
        centre = P + (R @ m.body_ipos[ids][None, ..., None])[..., 0]
        f = lambda v: v.astype(np.float32)  # noqa: E731
        np.savez(
            out / f"{clip['name']}.npz",
            fps=layout["fps"],
            quaternion_order="xyzw",
            joint_names=layout["joint_names"],
            body_names=layout["body_names"],
            joint_pos=f(q[:, order]),
            joint_vel=f(np.gradient(q, 1 / FPS, axis=0)[:, order]),
            body_pos_w=f(P),
            body_quat_w=f(Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(len(x), -1, 4)),
            body_lin_vel_w=f(np.gradient(centre, 1 / FPS, axis=0)),
            body_ang_vel_w=f(angular_velocity(R)),
        )
        np.savetxt(out / f"{clip['name']}.csv", np.concatenate((p_, quat, q), 1), delimiter=",", fmt="%.9f")
        print(f"{clip['name']}: {len(x)} frames, {len(bodies)} bodies -> {out / clip['name']}.npz, .csv")


if __name__ == "__main__":
    main()
