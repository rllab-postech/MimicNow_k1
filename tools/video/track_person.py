#!/usr/bin/env python3
"""Follow one person through a crowded video by clothing colour and position; runs in the GEM-X environment.

    PYTHONPATH=~/k1-motion/ort-gpu python track_person.py clip.mp4 track.npz --person 25.3:1325 0:1260 --other 0:935 0:1110 \
        [--detector weights/yolox_humanart.onnx]

--person / --other give examples as seconds:x (pixel column of the person's middle at that time): some of the person to follow, some of
the people that could be confused with them. Every person of every frame is detected and described by the colours of the
upper body and of the legs; the track is the cheapest path through all detections (dynamic programming over the whole
video), so a crossing or a short disappearance is decided from both sides. Output: boxes (T, 4) with NaN where the person
was not found, hidden (T): share of the box covered by people nearer to the camera, fps. Check the printed clean stretches: what
is hidden for long is guessed by the motion model.
"""

import argparse

import cv2
import numpy as np
import torch  # noqa: F401  (loads the CUDA libraries ONNX Runtime needs)
from gem.common.detectors.yolox import YOLOXONNX


def colours(p):
    if p.size == 0:
        return np.zeros(40, np.float32)
    h = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    z = np.r_[
        cv2.calcHist([h], [0, 1], None, [8, 4], [0, 180, 0, 256]).ravel(),
        cv2.calcHist([h], [2], None, [8], [0, 256]).ravel(),
    ]
    return z / max(z.sum(), 1)


def scan(video, detector):
    capture, F, B, H = cv2.VideoCapture(video), [], [], []
    t = 0
    while True:
        ok, f = capture.read()
        if not ok:
            break
        for box in detector.detect(f)[0]:
            x0, y0, x1, y1 = [int(max(0, v)) for v in box]
            h, cx, dx = y1 - y0, (x0 + x1) // 2, max(int(0.18 * (x1 - x0)), 4)
            if h > 0.23 * f.shape[0]:
                F.append(t), B.append(box)
                H.append(
                    np.r_[
                        colours(f[y0 + int(0.2 * h) : y0 + int(0.42 * h), cx - dx : cx + dx]),
                        colours(f[y0 + int(0.55 * h) : y0 + int(0.85 * h), cx - dx : cx + dx]),
                    ]
                )
        t += 1
    return np.array(F), np.array(B, np.float32), np.sqrt(np.array(H, np.float32)), t, capture.get(cv2.CAP_PROP_FPS)


def template(examples, at, x, height, look, fps):
    rows = []
    for e in examples:
        s, px = map(float, e.split(":"))
        i = at[min(round(s * fps), len(at) - 1)]
        j = i[np.abs(x[i] - px).argmin()] if len(i) else None
        if j is None or abs(x[j] - px) > 0.2 * height[j]:
            raise SystemExit(f"No person detected at {e}")
        rows.append(look[j])
    return rows


def follow(f, b, node, at, reach=30):
    x, height = (b[:, 0] + b[:, 2]) / 2, b[:, 3] - b[:, 1]
    best, prev = np.full(len(f), 1e9), np.full(len(f), -1)
    for t, i in enumerate(at):
        if not len(i):
            continue
        cost, back = np.full(len(i), 0.0 if t < 60 else 25.0), np.full(len(i), -1)
        j = np.arange(np.searchsorted(f, max(t - reach, 0)), np.searchsorted(f, t))
        if len(j):
            gap = (t - f[j])[None]
            move = np.hypot(x[i][:, None] - x[j][None], b[i, 3][:, None] - b[j, 3][None]) / height[i][:, None]
            e = (
                best[j][None]
                + 4 * np.maximum(move - 0.05 * gap, 0)
                + move
                + np.abs(np.log(height[i][:, None] / height[j][None]))
                + 0.12 * (gap - 1)
            )
            k = e.argmin(1)
            better = e[np.arange(len(i)), k] < cost
            cost, back = np.where(better, e[np.arange(len(i)), k], cost), np.where(better, j[k], -1)
        best[i], prev[i] = cost + node[i], back
    end = np.flatnonzero(f >= len(at) - 60)
    k, path = end[best[end].argmin()], []
    while k >= 0:
        path.append(k)
        k = prev[k]
    return np.array(path[::-1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video"), p.add_argument("output")
    p.add_argument("--person", nargs="+", required=True), p.add_argument("--other", nargs="*", default=[])
    p.add_argument("--detector", default="weights/yolox_humanart.onnx"), p.add_argument("--device", default="cuda")
    args = p.parse_args()
    f, b, look, count, fps = scan(args.video, YOLOXONNX(args.detector, score_thr=0.35, device=args.device))
    at = [np.flatnonzero(f == t) for t in range(count)]
    x, height = (b[:, 0] + b[:, 2]) / 2, b[:, 3] - b[:, 1]
    mine = np.sqrt(((look - np.mean(template(args.person, at, x, height, look, fps), 0)) ** 2).sum(1))
    node = mine - 0.62
    if args.other:
        others = np.min([np.sqrt(((look - r) ** 2).sum(1)) for r in template(args.other, at, x, height, look, fps)], 0)
        node = node + (mine - others).clip(-0.3, 0.6)
    path = follow(f, b, node, at)
    boxes, hidden = np.full((count, 4), np.nan, np.float32), np.ones(count, np.float32)
    for k in path:
        me, t = b[k], f[k]
        o = b[[j for j in at[t] if j != k and b[j, 3] > me[3] - 5]]
        wide = np.minimum(me[2], o[:, 2]) - np.maximum(me[0], o[:, 0])
        high = np.minimum(me[3], o[:, 3]) - np.maximum(me[1], o[:, 1])
        boxes[t], hidden[t] = me, min((wide.clip(0) * high.clip(0)).sum() / ((me[2] - me[0]) * (me[3] - me[1])), 1)
    np.savez(args.output, boxes=boxes, hidden=hidden, fps=fps)
    bad, runs, start, g = hidden > 0.35, [], 0, 0
    for t in range(count + 1):
        g = g + 1 if t < count and bad[t] else 0
        if (g == 15 or t == count) and start is not None:
            runs.append((start, t - g))
            start = None
        elif g == 0 and start is None:
            start = t
    print(
        f"found in {np.isfinite(boxes[:, 0]).mean():.1%} of {count} frames; clean stretches [s]:",
        [(round(a / fps, 1), round(e / fps, 1)) for a, e in runs if e - a > 5 * fps],
    )


if __name__ == "__main__":
    main()
