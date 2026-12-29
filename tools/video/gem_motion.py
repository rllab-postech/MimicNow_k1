#!/usr/bin/env python3
"""`gem-infer` with a person selection that cannot swap people: GEM_PERSON=<x in pixels> python gem_motion.py motion-video ...

GEM-X follows the ByteTrack ID with the largest summed area; among similar people side by side the IDs get lost or swapped
and the gaps are interpolated. Here a person is followed from frame to frame by position (nearest box centre and size). The
person is the one nearest to GEM_PERSON at the start of the clip or, without it, the tallest one over the clip.
"""

import os
import sys

import numpy as np
from gem.common.detectors import tracks
from gem.inference import body_video, cli

original = tracks.detect_track


def follow(raw, start):
    """Boxes (T, 4) of the person that starts as ``raw[first][start]``, and where they were observed."""
    first = next(t for t, b in enumerate(raw) if len(b))
    box, out, seen = raw[first][start], np.zeros((len(raw), 4), np.float32), np.zeros(len(raw), bool)
    for t in range(first, len(raw)):
        b = raw[t]
        if len(b):
            centre, size = (b[:, :2] + b[:, 2:]) / 2, b[:, 3] - b[:, 1]
            cost = np.linalg.norm(centre - (box[:2] + box[2:]) / 2, axis=1) + 0.5 * np.abs(size - (box[3] - box[1]))
            k = int(cost.argmin())
            if cost[k] < 0.35 * (box[3] - box[1]):
                box, seen[t] = b[k], True
                out[t] = box
    return out, seen


def given_track(count, bbox_enlarge):
    """The boxes of track_person.py (GEM_TRACK) on this segment's 30 Hz clock (its start: GEM_TRACK_START seconds)."""
    z = np.load(os.environ["GEM_TRACK"])
    source = np.round((float(os.environ.get("GEM_TRACK_START", 0)) + np.arange(count) / 30) * float(z["fps"])).astype(
        int
    )
    boxes = z["boxes"][source.clip(max=len(z["boxes"]) - 1)]
    seen = np.isfinite(boxes[:, 0])
    t, valid = np.arange(count), np.flatnonzero(seen)
    boxes = np.stack([np.interp(t, valid, boxes[valid, c]) for c in range(4)], 1).astype(np.float32)
    print(f"person given by the track file: seen in {seen.mean():.1%} of the frames", flush=True)
    empty = [np.zeros((0, 4), np.float32)] * count
    return tracks.TrackResult(
        t,
        boxes,
        tracks.square_crops(tracks.smooth_boxes(boxes), bbox_enlarge),
        np.zeros(count, np.int32),
        seen,
        (int(valid[0]), int(valid[-1])),
        empty,
        empty,
        empty,
        [np.zeros(0, np.float32)] * count,
        ["primary_track" if s else "primary_interpolated" for s in seen],
    )


def detect_track(frames, detector, *, bbox_enlarge=1.2, tracker_options=None):
    if os.environ.get("GEM_TRACK"):
        return given_track(len(frames), bbox_enlarge)
    result = original(frames, detector, bbox_enlarge=bbox_enlarge, tracker_options=tracker_options)
    raw = [np.asarray(b, np.float32).reshape(-1, 4) for b in result.raw_boxes]
    first = next(b for b in raw if len(b))
    people = [follow(raw, k) for k in range(len(first))]
    if os.environ.get("GEM_PERSON"):
        k = int(np.abs((first[:, 0] + first[:, 2]) / 2 - float(os.environ["GEM_PERSON"])).argmin())
    else:
        k = int(np.argmax([np.median((b[:, 3] - b[:, 1])[s]) * s.mean() for b, s in people]))
    boxes, seen = people[k]
    t, valid = np.arange(len(boxes)), np.flatnonzero(seen)
    boxes = np.stack([np.interp(t, valid, boxes[valid, c]) for c in range(4)], 1).astype(np.float32)
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    print(
        f"person {k + 1} of {len(first)}: seen in {seen.mean():.1%} of the frames, x from {x.min():.0f} to {x.max():.0f}, "
        f"height {np.median(boxes[:, 3] - boxes[:, 1]):.0f} px",
        flush=True,
    )
    import dataclasses

    return dataclasses.replace(
        result,
        boxes_xyxy=boxes,
        boxes_xys=tracks.square_crops(tracks.smooth_boxes(boxes), bbox_enlarge),
        observed_primary=seen,
        valid_span=(int(valid[0]), int(valid[-1])),
        selection_sources=["primary_track" if s else "primary_interpolated" for s in seen],
    )


body_video.detect_track = detect_track
sys.exit(cli.main())
