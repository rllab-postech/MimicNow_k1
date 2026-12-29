#!/usr/bin/env python3
"""SOMA joint frames (export_soma.py) -> K1 motion CSV, with ROBOTIS-GIT/soma-retargeter.

Runs in the soma-retargeter environment: retarget_k1.py soma.npz out_umr.csv
The CSV has the layout tools/prepare_k1.py reads: root position [m], root quaternion xyzw, 23 joint angles [rad], at the
source frame rate. The retargeter's own K1 model is Rev.1; its joint axes and limits are Rev.3's and its links differ from Rev.3's
by at most 2 mm.
"""

import argparse

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from soma_retargeter.animation.animation_buffer import AnimationBuffer
from soma_retargeter.animation.skeleton import Skeleton
from soma_retargeter.assets.ai_sapiens import AI_SAPIENS_JOINT_NAMES
from soma_retargeter.assets.bvh import load_bvh
from soma_retargeter.pipelines.newton_pipeline import NewtonPipeline
from soma_retargeter.utils import io_utils
from soma_retargeter.utils.space_conversion_utils import FacingDirectionType, SpaceConverter

OVERLAP, WARMUP, FADE = 90, 25, 12  # frames shared by consecutive chunks, the solver's settling time, the cross-fade
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")
CSV_JOINTS = (
    [f"{s}_{j}_joint" for s in ("left", "right") for j in LEG]
    + ["waist_yaw_joint"]
    + [f"{s}_{j}_joint" for s in ("left", "right") for j in ARM]
)


def local_transforms(R, P, parents):
    """World joint frames (T, J) -> parent-relative (T, J, 7): position, quaternion xyzw."""
    out = np.zeros((*P.shape[:2], 7), np.float32)
    for j, q in enumerate(parents):
        if q < 0:
            out[:, j, :3], rot = P[:, j], R[:, j]
        else:
            inv = np.swapaxes(R[:, q], 1, 2)
            out[:, j, :3], rot = (inv @ (P[:, j] - P[:, q])[..., None])[..., 0], inv @ R[:, j]
        out[:, j, 3:] = Rotation.from_matrix(rot).as_quat()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("soma"), p.add_argument("output")
    p.add_argument(
        "--leg",
        type=float,
        default=0.825,
        help="Hip-to-ankle length [m] at which the K1's knees bend like the person's",
    )
    p.add_argument("--chunk", type=int, default=300, help="Frames per chunk of the batch")
    args = p.parse_args()
    z = np.load(args.soma, allow_pickle=False)
    skeleton, zero = load_bvh(str(io_utils.get_config_file("soma", "soma_zero_frame0.bvh")))
    names, parents = [str(n) for n in z["names"]], [int(q) for q in skeleton.parent_indices]
    rig_parents = [int(q) for q in z["parents"]]
    rig_parents[0] = -1
    if names != list(skeleton.joint_names) or rig_parents != parents:
        raise ValueError("GEM-X's and the retargeter's SOMA skeletons differ")
    world, fps = z["transforms"].astype(np.float64), float(z["fps"])
    R, P = world[..., :3, :3], world[..., :3, 3]
    # The retargeter scales every person as if 1.7 m tall: with shorter legs the K1 crouches, with longer ones its knees lock.
    at = lambda n: P[:, names.index(n)]  # noqa: E731
    leg = (
        np.mean(
            [
                np.median(np.linalg.norm(at(s + a) - at(s + b), axis=1))
                for s in ("Left", "Right")
                for a, b in (("Leg", "Shin"), ("Shin", "Foot"))
            ]
        )
        * 2
    )
    print(f"leg length {leg:.3f} m, scaled by {args.leg / leg:.3f}")
    P *= args.leg / leg
    R[:, 0], P[:, 0] = np.eye(3), 0.0  # the root stays at the origin; the hips carry the motion
    local = local_transforms(R, P, parents)
    spread = np.ptp(local[:, 2:, :3], axis=0).max()
    print(f"bone offsets vary by at most {1e3 * spread:.2f} mm over the clip")
    rest = np.median(local, axis=0)
    # Same joint-frame convention? Every bone must point the same way in its parent's frame on both rigs (their rest poses
    # differ, so orientations cannot be compared directly).
    a, b = rest[2:, :3], np.asarray(zero.local_transforms)[0][2:, :3]
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    use = (na > 0.01) & (nb > 0.01)
    angle = np.degrees(np.arccos(np.clip((a * b).sum(1) / np.maximum(na * nb, 1e-9), -1, 1))) * use
    print(f"bone directions of the two rigs differ by at most {angle.max():.1f} deg ({names[2 + int(angle.argmax())]})")
    if angle.max() > 10:
        raise ValueError("GEM-X's and the retargeter's joint-frame conventions differ")
    rest[1, :3] = P[0, 1]
    rest[:, 3:] = local_transforms(z["t_pose"][None], np.zeros((1, len(names), 3)), parents)[0, :, 3:]
    source = Skeleton(len(names), names, parents, rest.astype(np.float32))
    # The solver steps through a motion frame by frame, but solves a batch of motions at once: a long motion is cut into
    # overlapping chunks, which are cross-faded afterwards.
    T, step = len(local), args.chunk
    starts = list(range(0, max(T - OVERLAP, 1), step))
    if len(starts) > 1 and T - starts[-1] < 2 * OVERLAP:
        starts.pop()
    ends = [min(s + step + OVERLAP, T) for s in starts[:-1]] + [T]
    buffers = []
    for s, e in zip(starts, ends):
        frames = np.zeros((e - s, len(names)), dtype=wp.transform)
        frames[:] = local[s:e]
        buffers.append(AnimationBuffer(source, e - s, fps, frames))
    pipeline = NewtonPipeline(source, "soma", "ai_sapiens")
    offset = SpaceConverter(FacingDirectionType.MUJOCO).transform(wp.transform_identity())
    pipeline.add_input_motions(buffers, [offset] * len(buffers), scale_animation=True)
    q = np.zeros((T, 7 + len(CSV_JOINTS)))
    for k, (motion, s, e) in enumerate(zip(pipeline.execute(), starts, ends)):
        x = np.stack([np.asarray(motion.get_data(t), np.float64) for t in range(motion.num_frames)])
        if len(x) != e - s:
            raise RuntimeError(f"The retargeter returned {len(x)} frames for {e - s}")
        if k:
            a = q[s : s + OVERLAP]
            x[:OVERLAP, 3:7] *= np.where((a[:, 3:7] * x[:OVERLAP, 3:7]).sum(1, keepdims=True) < 0, -1, 1)
            # fade where the two solutions agree best, after the later chunk has settled from its start pose
            gap = np.degrees(np.abs(a[:, 7:] - x[:OVERLAP, 7:])).max(1)
            at = min(range(WARMUP, OVERLAP - FADE + 1), key=lambda m: gap[m : m + FADE].max())
            print(f"chunk {k}: joints differ by at most {gap[at : at + FADE].max():.1f} deg where it is joined")
            w = np.clip((np.arange(OVERLAP) - at + 1) / (FADE + 1), 0, 1)[:, None]
            x[:OVERLAP] = a * (1 - w) + x[:OVERLAP] * w
        q[s:e] = x
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    order = [list(AI_SAPIENS_JOINT_NAMES).index(n) for n in CSV_JOINTS]
    np.savetxt(args.output, np.concatenate((q[:, :7], q[:, 7:][:, order]), 1), delimiter=",", fmt="%.9f")
    print(f"{args.output}: {len(q)} frames at {fps:g} fps")


if __name__ == "__main__":
    main()
