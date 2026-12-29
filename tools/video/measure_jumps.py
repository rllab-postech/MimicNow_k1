#!/usr/bin/env python3
"""Height of the feet above the floor during hops, measured in the picture of a fixed camera -> .npz for prepare_k1.py --lift.

    .venv/bin/python tools/video/measure_jumps.py soma.npz lift.npz motion_0.pt [motion_1.pt ...] --starts 0 46.3 ...

GEM-X's contact clean-up flattens hops to a few cm. With a fixed camera the 2D keypoints show how far the lower foot and the hips rise at the
same time; the person's own height gives the scale. The height is kept as measured, not scaled to the robot: it belongs to the time
in the air. Rises shorter than 0.1 s or longer than 0.7 s are not hops (steps towards or away from the camera, standing up).
Meant for exercises on the spot, facing the camera. In a dance, steps towards the camera and weight shifts look the same: check the
listed hops in the video before using them.
"""

import argparse

import numpy as np
from scipy.ndimage import maximum_filter1d
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("soma"), p.add_argument("output"), p.add_argument("motions", nargs="+")
    p.add_argument("--starts", type=float, nargs="+", default=[0.0])
    p.add_argument("--least", type=float, default=0.04, help="Smallest hop [m]")
    args = p.parse_args()
    z = np.load(args.soma, allow_pickle=False)
    names, P, fps = [str(n) for n in z["names"]], z["transforms"][..., 1, 3].astype(np.float64), float(z["fps"])
    N, use = len(P), ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase", "Hips", "HeadEnd")
    y = {n: np.full(N, np.nan) for n in use}
    for path, start in zip(args.motions, args.starts, strict=True):
        k2 = torch.load(path, map_location="cpu", weights_only=False)["conditions"]["kp2d_native77"][0].numpy()
        s = round((start - args.starts[0]) * fps)
        e = min(s + len(k2), N)
        for n in use:
            y[n][s:e] = k2[: e - s, names.index(n) - 1, 1]  # the keypoints leave out the root
    for n in use:
        ok = np.isfinite(y[n])
        y[n] = np.interp(np.arange(N), np.flatnonzero(ok), y[n][ok])
    height = P[:, names.index("HeadEnd")] - np.minimum(P[:, names.index("LeftFoot")], P[:, names.index("RightFoot")])
    pixels = np.maximum(y["LeftFoot"], y["RightFoot"]) - y["HeadEnd"]
    upright = pixels > np.percentile(pixels, 60)
    scale = np.median(height[upright]) / np.median(pixels[upright])
    rise = lambda v: maximum_filter1d(v, round(0.9 * fps) | 1) - v  # noqa: E731  image rows grow downwards
    # a hop lifts both feet and the hips together; in a step the feet move one after the other and part from each other
    feet = np.min([rise(y[n]) for n in use[:4]], 0) * scale
    apart = np.abs(y["LeftFoot"] - y["RightFoot"]) * scale
    lift = np.minimum(feet, rise(y["Hips"]) * scale)
    out, hops = np.zeros(N), []
    edge = np.flatnonzero(np.diff(np.r_[0, (lift > 0.02).astype(int), 0]))
    for a, b in zip(edge[::2], edge[1::2]):
        peak = lift[a:b].max()
        if apart[a:b].mean() > 0.6 * peak or peak < args.least or not 0.1 * fps <= b - a <= 0.7 * fps:
            continue
        air = np.sqrt(8 * peak / 9.81) * fps  # frames a body needs for this height
        if b - a < 0.5 * air:
            continue
        centre = (np.arange(a, b) * lift[a:b]).sum() / lift[a:b].sum()
        t = np.arange(max(int(centre - air), 0), min(int(centre + air) + 2, N))
        out[t] = np.maximum(
            out[t], np.maximum(peak * (1 - ((t - centre) / (air / 2)) ** 2), 0)
        )  # the flight's parabola
        hops.append((float(centre / fps), float(peak)))
    np.savez(args.output, hops=np.array(hops).reshape(-1, 2), lift=out, fps=fps)
    print(
        f"{100 * scale:.3f} cm per pixel; {len(hops)} hops"
        + (f", median {100 * np.median([h for _, h in hops]):.1f} cm" if hops else "")
    )
    print("hops (s, cm):", [(round(t, 1), round(100 * h, 1)) for t, h in hops])


if __name__ == "__main__":
    main()
