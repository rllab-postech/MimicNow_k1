#!/usr/bin/env python3
"""Prepare the ROBOTIS AI Sapiens K1 Rev.3: robot assets, motion store and clip taxonomy.

    MIMICNOW_ROBOT=k1 .venv/bin/python tools/prepare_k1.py --ai-sapiens ../cyclo_lab/third_party/ai_sapiens \
        --motions data/k1_motions/dance1.npz data/k1_motions/dance2.npz

Input: a checkout of ROBOTIS-GIT/ai_sapiens, and robot-motion .npz files in the format of ROBOTIS-GIT/cyclo_lab
(source/cyclo_lab/data/motions/K1_rev3: named joints and bodies at 50 Hz, link poses in the world frame). Output:
  data/k1_description/mjcf/k1.xml, meshes/   the Rev.3 MJCF with its collision geometry only
  data/k1_description/collision_pairs.json   the body pairs that can collide (tools/fit_body_gaps.py)
  data/k1_usd/k1/                            the MJCF converted to USD (Isaac Sim MJCF importer)
  data/k1_motions/store/                     states.npy, library.json (layout: mimicnow/motion.py)
  configs/curricula/k1_categories.json       one group, one family per clip

Motions may also be headerless *_umr.csv files of ROBOTIS-GIT/UMR (root position [m], root quaternion xyzw, the 23 joint
angles [rad] in JOINT_NAMES order), at --csv-fps frames per second; they are resampled to 50 Hz (linear, SLERP for the root rotation).
For every motion the tool prints how far the feet go below and stay above the floor; --ground moves a CSV motion
vertically so that its feet rest on the floor, following a slow drift of the floor. Example, a store of its own:

    MIMICNOW_ROBOT=k1 .venv/bin/python tools/prepare_k1.py --motions clip_umr.csv --csv-fps 30 --ground \
        --store data/k1_motions/clip --taxonomy configs/curricula/k1_clip.json

Moments in which a joint moves faster than --speed-limit (80%) of what its motor can do are slowed down, so that the robot can follow. An existing
store is brought to the limit with its own folder as --motions and --store.

Velocities are central differences of the positions (one-sided at the ends); the velocities stored
in the .npz are used as a check only.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from clear_arms import clear_arms  # noqa: E402
from k1_motion import (  # noqa: E402
    FPS,
    continuous,
    floor_height,
    foot_heights,
    make_states,
    mat_to_quat,
    resample,
    smooth_track,
    split_states,
)
from repair_motion import bridge, clear_floor, hop_motion, limit_crouch, limit_speed  # noqa: E402


def load_csv(path, joint_names, xml, limits, args):
    """States of a *_umr.csv motion at 50 Hz, with its feet on the floor, and the number of its frames."""
    fps, cutoff = args.csv_fps, args.smooth_hz
    x = np.loadtxt(path, delimiter=",", ndmin=2)
    if x.shape[1] != 7 + len(joint_names) or not np.isfinite(x).all():
        raise ValueError(f"{path}: expected {7 + len(joint_names)} finite columns, got {x.shape[1]}")
    norm = np.linalg.norm(x[:, 3:7], axis=1, keepdims=True)
    if np.abs(norm - 1).max() > 0.01:
        raise ValueError(f"{path}: columns 4-7 are not unit quaternions")
    p, quat, q = resample(x[:, :3], (x[:, 3:7] / norm)[:, [3, 0, 1, 2]], x[:, 7:], fps)
    if cutoff:
        p, quat, q = (smooth_track(x_, cutoff) for x_ in (p, continuous(quat), q))
        quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    outside = np.maximum(limits[0] - q, q - limits[1]).max()
    q = np.clip(q, *limits)
    height = foot_heights(p, quat, q, joint_names, xml)
    if args.ground:
        shift = floor_height(height, args.flight)
        p[:, 2] -= shift
        height = height - shift
        if args.lift:  # hops measured in the video (tools/video/measure_jumps.py)
            hops = np.load(args.lift)["hops"]
            p, q, up, error = hop_motion(p, quat, q, joint_names, xml, height, hops, args.hop_scale)
            height = foot_heights(p, quat, q, joint_names, xml)
            print(f"{path.stem}: {len(hops)} hops of up to {100 * up.max():.1f} cm; leg solution within {1e3 * error:.1f} mm")
        print(f"{path.stem}: moved vertically by {-100 * shift.max():+.1f} to {-100 * shift.min():+.1f} cm")
    states = make_states(p, quat, q)
    print(
        f"{path.stem}: {len(x)} frames at {fps:g} fps -> {len(p)} at {FPS}; feet from {100 * height.min():.1f} to "
        f"{100 * height.max():.1f} cm above the floor (median {100 * np.median(height):.1f}); joints up to "
        f"{max(outside, 0.0):.3f} rad outside their limits (clipped); peak joint speed {np.abs(states[:, 18 + len(joint_names) :]).max():.1f} rad/s"
    )
    return states, len(x)


def load_npz(path, joint_names):
    """States of a motion of cyclo_lab, how far its stored velocities are from ours, and its body positions."""
    z = np.load(path, allow_pickle=False)
    if int(z["fps"][0]) != FPS:
        raise ValueError(f"{path}: {z['fps'][0]} fps, need {FPS} (cyclo_lab scripts/tools/motion/csv_to_npz.py --output_fps 50)")
    names, bodies, order = ([str(n) for n in z["joint_names"]], [str(n) for n in z["body_names"]], str(z["quaternion_order"]))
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
    states = make_states(p, quat, q)
    stored = {
        "root v": (states[:, 12:15], z["body_lin_vel_w"][:, pelvis]),
        "root w": (states[:, 15:18], z["body_ang_vel_w"][:, pelvis]),
        "joint v": (states[:, 18 + len(joint_names) :], z["joint_vel"][:, [names.index(n) for n in joint_names]]),
    }
    report = {k: float(np.sqrt(np.mean((a - b) ** 2))) for k, (a, b) in stored.items()}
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


def sources_of(paths, args, robot):
    """One (library entry, states) per motion: read and put on the floor, not corrected yet."""
    for path in map(Path, paths):
        if path.is_dir():  # motions of a store, before any correction
            old = json.loads((path / "library.json").read_text())
            args.bridge, args.lowest = args.bridge or old.get("bridge"), args.lowest or old.get("lowest")
            args.clear_floor |= old.get("clear_floor", False)
            kept = path / "states_before_speed_limit.npy"
            # Slowing down makes a motion longer, so the two files have different rows. The parts of a split store have no rows before.
            uncorrected = bool(old.get("speed_limit")) and kept.exists() and all("first_row_before" in c for c in old["motions"])
            x = np.load(kept if uncorrected else path / "states.npy")
            for c in old["motions"]:
                first, count = (c[k] for k in (("first_row_before", "frames_before") if uncorrected else ("first_row", "resampled_frames")))
                yield {k: c[k] for k in ("name", "source", "source_sha256", "source_frames")}, x[first : first + count]
            continue
        if path.suffix == ".csv":
            states, frames = load_csv(path, robot.JOINT_NAMES, robot.MJCF_PATH, joint_limits(), args)
        else:
            states, report, tracks = load_npz(path, robot.JOINT_NAMES)
            frames, error = len(states), check_kinematics(states, tracks)
            print(f"{path.stem}: {frames} frames; FK vs file {1e3 * error:.2f} mm (max); velocity RMS difference {report}")
            if error > 0.005:
                raise ValueError(f"{path}: the K1 Rev.3 kinematics do not reproduce the file's body positions")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        yield {"name": path.stem, "source": path.name, "source_sha256": digest, "source_frames": frames}, states


def joint_limits():
    from mimicnow.kinematics import RobotKinematics

    kin = RobotKinematics("cpu")
    return kin.q_lo.double().numpy(), kin.q_hi.double().numpy()


def correct(name, states, args, arm_gap, robot):
    """A motion that the robot can do: repaired passages, hands out of the body, joints within the speed of their motors."""
    before, names = len(states), robot.JOINT_NAMES
    if args.bridge or args.lowest:
        p, R, q = split_states(states)
        for passage in args.bridge or []:
            p, R, q = bridge(p, R, q, *map(float, passage.split(":")))
            print(f"{name}: {passage} s replaced by a transition")
        if args.lowest:
            p, R, q, lines = limit_crouch(p, R, q, names, robot.MJCF_PATH, args.lowest)
            print("".join(f"{name}: {line}\n" for line in lines), end="")
        states = make_states(p, mat_to_quat(R), q)
    if states[:, 2].min() < 0.5:
        low, at = states[:, 2].min(), states[:, 2].argmin() / FPS
        print(f"{name}: CAUTION, the pelvis goes down to {low:.2f} m at {at:.1f} s: kneeling is hard on the robot, try --lowest 0.6")
    if arm_gap:
        p, R, q = split_states(states)
        q, line = clear_arms(p, mat_to_quat(R), q, names, robot.MJCF_PATH, arm_gap, joint_limits())
        states = np.concatenate((states[:, :18], q, np.gradient(q, 1 / FPS, axis=0)), 1).astype(np.float32)
        print(f"{name}: {line}")
    if args.clear_floor:
        p, R, q, (most, at) = clear_floor(*split_states(states), names, robot.MJCF_PATH)
        states = make_states(p, mat_to_quat(R), q)
        print(f"{name}: raised by up to {100 * most:.1f} cm at {at:.2f} s, so that only the feet may be in the floor")
    if args.speed_limit:
        limits = np.array([robot.motor_of(n)[1] for n in names])
        share = lambda x: np.abs(np.diff(split_states(x)[2], axis=0) * FPS / limits)  # noqa: E731
        fast = share(states)
        states, delay = limit_speed(states, limits, args.speed_limit)
        print(
            f"{name}: fastest joint {names[fast.max(0).argmax()]} at {fast.max():.0%} of its motor's limit, now {share(states).max():.0%}; "
            f"slower moments put it up to {delay.max():.2f} s behind the original, {len(states) / FPS:.1f} s long (was {before / FPS:.1f})"
        )
    return states


def split_clips(motions, seconds):
    """Clips of ``seconds``. They overlap by 2 s, so that no moment is seen only next to a clip's end, where the goal stops."""
    size, step = round(seconds * FPS), round((seconds - 2) * FPS)
    for clip, states in motions:
        clip = {k: v for k, v in clip.items() if k not in ("first_row_before", "frames_before")}  # those of the whole motion
        starts = range(0, max(len(states) - 2 * FPS, 1), step)
        for k, s in enumerate(starts):
            part = states[s : s + size] if k + 1 < len(starts) else states[s:]
            yield clip | {"name": f"{clip['name']}_{k:03d}", "start_in_source": s / FPS}, part


def write_store(store, taxonomy, motions, settings):
    """states.npy, library.json and the taxonomy: one group, one family per clip."""
    row, clips = 0, []
    for clip, states in motions:
        clips.append(clip | {"resampled_frames": len(states), "first_row": row, "last_row": row + len(states) - 1})
        row += len(states)
    names = [c["name"] for c in clips]
    if len(set(names)) != len(names):
        raise ValueError("Clip names must be unique")
    store.mkdir(parents=True, exist_ok=True)
    np.save(store / "states.npy", np.concatenate([states for _, states in motions]))
    digest = hashlib.sha256((store / "states.npy").read_bytes()).hexdigest()
    library = {"num_frames": row, **settings, "states_sha256": digest, "motions": clips}
    (store / "library.json").write_text(json.dumps(library, indent=1) + "\n")
    families = {
        "format": "bones_categories_v1",
        "motion_count": len(names),
        "motion_names_sha256": hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest(),
        "groups": [{"id": 0, "package": "k1", "category": "motions"}],
        "families": [{"id": i, "group_id": 0, "content_name": n} for i, n in enumerate(names)],
        "clip_group_ids": [0] * len(names),
        "clip_family_ids": list(range(len(names))),
    }
    taxonomy.parent.mkdir(parents=True, exist_ok=True)
    taxonomy.write_text(json.dumps(families, indent=2) + "\n")
    print(f"store: {len(names)} clips, {row} frames in {store}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ai-sapiens", help="Checkout of ROBOTIS-GIT/ai_sapiens (omit to keep the prepared assets)")
    p.add_argument("--model", help="MJCF of a K1 with added parts and the same joints, instead of --ai-sapiens (MIMICNOW_ROBOT=k1_guard)")
    p.add_argument("--motions", nargs="+", required=True, help=".npz or .csv motions, or the folder of an existing store")
    p.add_argument(
        "--bridge",
        nargs="+",
        metavar="START:END",
        help="Replace these passages [s] by smooth transitions: moments the extraction got wrong",
    )
    p.add_argument(
        "--lowest", type=float, help="Keep the pelvis above this height [m], both feet on the floor; 0.6 turns kneeling into a lunge"
    )
    p.add_argument(
        "--clear-floor", action="store_true", help="Raise the robot where a part other than the feet would be in the floor: rolls"
    )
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
    p.add_argument("--split", type=float, default=0.0, help="Cut the motions into clips of this many seconds, for training")
    p.add_argument("--store", default=str(ROOT / "data/k1_motions/store"))
    p.add_argument("--taxonomy", default=str(ROOT / "configs/curricula/k1_categories.json"))
    args = p.parse_args()
    if os.environ.get("MIMICNOW_ROBOT") not in ("k1", "k1_guard"):
        p.error("Set MIMICNOW_ROBOT=k1 (or k1_guard)")
    if args.model and os.environ["MIMICNOW_ROBOT"] == "k1":
        p.error("--model would replace the K1 itself: set MIMICNOW_ROBOT=k1_guard")
    return args


def main():
    args = parse_args()
    from mimicnow import robot

    if args.ai_sapiens or args.model:
        from k1_assets import prepare_assets

        prepare_assets(args.ai_sapiens, robot.DESCRIPTION_DIR, robot.MJCF_PATH, robot.USD_PATH, args.model)
    motions, originals, row = [], [], 0
    for clip, states in list(sources_of(args.motions, args, robot)):
        gap = args.arm_gap if args.arm_gap is not None else 0.025 if clip["source"].endswith(".csv") else 0.0
        clip |= {"first_row_before": row, "frames_before": len(states), "arm_gap": gap}
        originals.append(states)
        row += len(states)
        motions.append((clip, correct(clip["name"], states, args, gap, robot)))
    store, settings = (
        Path(args.store),
        {
            "robot": robot.ROBOT,
            "speed_limit": args.speed_limit,
            "arm_gap": motions[0][0]["arm_gap"],
            "bridge": args.bridge,
            "lowest": args.lowest,
            "clear_floor": args.clear_floor,
        },
    )
    if args.split:  # the parts only
        motions = list(split_clips(motions, args.split))
    write_store(store, Path(args.taxonomy), motions, settings)
    if args.speed_limit and not args.split:
        np.save(store / "states_before_speed_limit.npy", np.concatenate(originals))


if __name__ == "__main__":
    main()
