#!/usr/bin/env python3
"""GEM-X motions (.pt of `gem-infer motion-video`) -> posed SOMA joint frames (.npz) for retarget_k1.py.

Runs in the GEM-X environment (NVlabs/GEM-X 1.1, SOMA 0.3.3): export_soma.py out.npz motion.pt [motion2.pt ...] --soma-assets DIR
Several motions are consecutive, overlapping segments of one video (--starts: their start times in seconds). GEM-X gives each its own
world frame, so every segment is moved (heading, position) onto the previous one over the overlap and cross-faded there; all
segments use the same mean body shape.
Output: transforms (T, 78, 4, 4) world joint frames in metres, Y up; parents (78); names; t_pose (78, 3, 3), the
joint frames' orientation in the rig's T-pose; fps.
"""

import argparse

import numpy as np
import torch
from gem.common.soma import SomaFixedGs1BodyAdapter, SomaRuntimeConfig
from scipy.spatial.transform import Rotation, Slerp


def align(new, old):
    """Rigid motion about the vertical axis (and translation) that takes joint positions ``new`` (N, 3) to ``old``."""
    a, b = new - new.mean(0), old - old.mean(0)
    yaw = np.arctan2((a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]).sum(), (a[:, 0] * b[:, 0] + a[:, 2] * b[:, 2]).sum())
    M = np.eye(4)
    M[:3, :3] = Rotation.from_euler("y", yaw).as_matrix()
    M[:3, 3] = old.mean(0) - M[:3, :3] @ new.mean(0)
    return M


def blend(a, b):
    """Cross-fade two (n, 78, 4, 4) tracks of the same frames."""
    out, n = a.copy(), len(a)
    w = (np.arange(n) + 1) / (n + 1)
    w = w * w * (3 - 2 * w)
    out[..., :3, 3] = a[..., :3, 3] * (1 - w[:, None, None]) + b[..., :3, 3] * w[:, None, None]
    for t in range(n):
        for j in range(a.shape[1]):
            out[t, j, :3, :3] = Slerp([0, 1], Rotation.from_matrix(np.stack((a[t, j, :3, :3], b[t, j, :3, :3]))))(
                w[t]
            ).as_matrix()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output"), p.add_argument("motions", nargs="+"), p.add_argument("--soma-assets", required=True)
    p.add_argument("--starts", type=float, nargs="+", default=[0.0])
    p.add_argument("--fade", type=int, default=15, help="Frames of the cross-fade in the middle of an overlap")
    args = p.parse_args()
    if len(args.starts) != len(args.motions):
        p.error("--starts needs one time per motion")
    results = [torch.load(m, map_location="cpu", weights_only=False) for m in args.motions]
    fps = float(results[0]["sampling_fps"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    body = SomaFixedGs1BodyAdapter(
        SomaRuntimeConfig(
            data_root=args.soma_assets,
            device=device,
            lod="xlo",
            mode="warp",
            apply_correctives=False,
            enable_procedural_transforms=True,
            procedural_reference="runtime",
        )
    )
    shape = {
        k: torch.cat([r["pred_soma_params_global"][k][0] for r in results]).mean(0)
        for k in ("identity_coeffs", "scale_params")
    }
    tracks = []
    for r in results:
        params = dict(r["pred_soma_params_global"])
        params.update({k: v.expand(1, params["transl"].shape[1], -1) for k, v in shape.items()})
        with torch.inference_mode():
            tracks.append(
                body(**{k: v.to(device) for k, v in params.items()}, return_joints_only=True)["transforms"][0]
                .cpu()
                .numpy()
                .astype(np.float64)
            )
    track, first = tracks[0], round(args.starts[0] * fps)
    for new, start in zip(tracks[1:], args.starts[1:]):
        at = round(start * fps) - first
        n = min(len(track) - at, len(new))
        if n < args.fade + 2:
            raise SystemExit(f"Segments must overlap by more than {args.fade} frames")
        best = None
        for m in range(
            5, n - args.fade - 4
        ):  # the join where the two segments agree best (away from the segments' ends)
            a, b = track[at + m : at + m + args.fade, 1:, :3, 3], new[m : m + args.fade, 1:, :3, 3]
            M = align(b.reshape(-1, 3), a.reshape(-1, 3))
            d = np.linalg.norm(a - (b @ M[:3, :3].T + M[:3, 3]), axis=-1)
            if best is None or d.mean() < best[0]:
                best = d.mean(), at + m, M, d
        _, mid, M, gap = best
        new = M @ new
        a, b = track[mid : mid + args.fade], new[mid - at : mid - at + args.fade]
        print(
            f"joined at {(first + mid) / fps:.1f} s: joints differ by {100 * gap.mean():.1f} cm on average, {100 * gap.max():.1f} cm at most"
        )
        track = np.concatenate((track[:mid], blend(a, b), new[mid - at + args.fade :]))
    rig = body.runtime
    np.savez(
        args.output,
        transforms=track.astype(np.float32),
        names=np.array(rig.public_joint_names),
        parents=rig.public_joint_parent_ids.cpu().numpy(),
        t_pose=rig.t_pose_world[rig.public_transform_joint_indices, :3, :3].cpu().numpy(),
        fps=fps,
    )
    print(f"{args.output}: {len(track)} frames at {fps:g} fps")


if __name__ == "__main__":
    main()
