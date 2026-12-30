"""Recordings of the CMU motion capture library as keypoints of a person, and several of them joined into one motion.

Keypoints are (frames at 50 Hz, len(POINTS), 3) in metres: x forward, y left, z up.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

FPS = 50
UNIT = 0.0254 / 0.45  # length unit of the library's files [m]
LEG = ("UpLeg", "Leg", "Foot", "ToeBase", "ToeBase_end")
ARM = ("Arm", "ForeArm", "Hand", "HandIndex1")
POINTS = ["Hips", "Neck", "Head", *(side + part for parts in (LEG, ARM) for side in ("Left", "Right") for part in parts)]


def read_bvh(path):
    """Joint names (an end site is NAME_end), parents, offsets, channels, seconds per frame and the channel values (frames, channels)."""
    words = open(path).read().split()
    names, parents, offsets, channels, stack, i = [], [], [], [], [], 0
    while words[i] != "MOTION":
        word = words[i]
        if word in ("ROOT", "JOINT", "End"):
            names.append(words[i + 1] if word != "End" else f"{names[-1]}_end")
            parents.append(stack[-1] if stack else -1)
            offsets.append(None), channels.append([])
            i += 2
        elif word == "OFFSET":
            offsets[-1] = [float(x) for x in words[i + 1 : i + 4]]
            i += 4
        elif word == "CHANNELS":
            count = int(words[i + 1])
            channels[-1] = words[i + 2 : i + 2 + count]
            i += 2 + count
        else:
            if word == "{":
                stack.append(len(names) - 1)
            elif word == "}":
                stack.pop()
            i += 1
    frames, step = int(words[i + 2]), float(words[i + 5])
    return names, parents, np.array(offsets), channels, step, np.array(words[i + 6 :], float).reshape(frames, -1)


def joint_positions(parents, offsets, channels, values):
    position, rotation, column = [], [], 0
    for parent, offset, kinds in zip(parents, offsets, channels):
        local, turn = np.tile(offset, (len(values), 1)), Rotation.identity(len(values))
        if kinds:
            own = values[:, column : column + len(kinds)]
            column += len(kinds)
            shifts, turns = ([k for k, kind in enumerate(kinds) if what in kind] for what in ("position", "rotation"))
            local = own[:, shifts] if shifts else local
            turn = Rotation.from_euler("".join(kinds[k][0] for k in turns), own[:, turns], degrees=True)
        if parent < 0:
            position.append(local), rotation.append(turn)
        else:
            position.append(position[parent] + rotation[parent].apply(local)), rotation.append(rotation[parent] * turn)
    return np.stack(position, 1)


def load(path):
    """Keypoints of a recording, standing on the floor. Its first frame, a T-pose, is left out."""
    names, parents, offsets, channels, step, values = read_bvh(path)
    x = joint_positions(parents, offsets, channels, values[1:])[:, [names.index(p) for p in POINTS]] * UNIT
    x = np.stack((x[..., 2], x[..., 0], x[..., 1]), -1)  # the file: y up, z forward
    t = np.arange(0, (len(x) - 1) * step, 1 / FPS) / step
    i = t.astype(int)
    u = (t - i)[:, None, None]
    x = x[i] * (1 - u) + x[np.minimum(i + 1, len(x) - 1)] * u
    x[..., 2] -= np.percentile(x[..., 2].min(1), 10)
    return x


def turned(x, angle):
    c, s = np.cos(angle), np.sin(angle)
    return x @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def heading(x, i, reach=10):
    d = x[min(i + reach, len(x) - 1), 0] - x[max(i - reach, 0), 0]
    return np.arctan2(d[1], d[0])


def join(a, i, b, j, blend=6):
    """``a`` up to frame i, then ``b`` from frame j: placed where ``a`` is, in its direction, blended over ``blend`` frames to both sides."""
    b = turned(b, heading(a, i) - heading(b, j))
    b = b + np.r_[a[i, 0, :2] - b[j, 0, :2], 0]
    h = min(blend, i, j, len(a) - 1 - i, len(b) - 1 - j)
    u = np.linspace(0, 1, 2 * h + 1)
    u = (u * u * (3 - 2 * u))[:, None, None]
    return np.concatenate((a[: i - h], a[i - h : i + h + 1] * (1 - u) + b[j - h : j + h + 1] * u, b[j + h + 1 :]))


def compose(recordings, passages, hold):
    """One motion along x from (first frame, last frame) of every recording, with ``hold`` seconds of standing still at the end."""
    motion, start = recordings[0], 0  # start: row of the newest recording's frame 0
    for k in range(1, len(recordings)):
        end, first = start + passages[k - 1][1], passages[k][0]
        motion = join(motion, end, recordings[k], first)
        start = end - first
    motion = motion[passages[0][0] : start + passages[-1][1]]
    way = motion[-1, 0] - motion[0, 0]
    motion = turned(motion, -np.arctan2(way[1], way[0]))
    motion[..., :2] -= motion[0, 0, :2]
    still = round(hold * FPS)
    if still:
        motion = np.concatenate((motion, np.repeat(motion[-1:], still, 0)))
        motion[-2 * still :] = gaussian_filter1d(motion, 6, axis=0, mode="nearest")[-2 * still :]
    return motion


def stretch(x, factor):
    """The same motion, ``factor`` times as long."""
    if factor == 1:
        return x
    t = np.linspace(0, len(x) - 1, round(len(x) * factor))
    i = t.astype(int).clip(max=len(x) - 2)
    u = (t - i)[:, None, None]
    return x[i] * (1 - u) + x[i + 1] * u
