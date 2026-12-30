#!/usr/bin/env python3
"""Video of a K1 policy in the evaluator's simulator, next to the reference motion.

    .venv/bin/python scripts/record_video.py --checkpoint runs/<run>/final.pt --out-dir runs/<run>/videos
    .venv/bin/python scripts/record_video.py --saved --out-dir runs/<run>/videos
    .venv/bin/python scripts/record_video.py --untrained --device cpu --out-dir runs/untrained_k1
    .venv/bin/python scripts/record_video.py --preview --motion-dir data/k1_motions/<name> --source-video clip.mp4 --out-dir DIR

Every clip is simulated once from its first frame, with the evaluator's physics and protocol (scripts/evaluate.py);
--saved renders the <clip>.npz files that are already in --out-dir (from scripts/evaluate.py --states-dir or an earlier
recording) without a simulation; --untrained applies only the PD action that follows the reference (the policy's prior, no network). The simulation is
not stopped at a failure: the frame at which the evaluator would have failed the clip is written on the video. States
are saved to <clip>.npz, videos (left: reference, right: simulation) to <clip>.mp4. --source-video adds the video a single
motion was extracted from as the first panel; --preview shows the reference motion only, without any simulation.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "egl")
W, H, FPS = 640, 720, 50


def find_scene():
    """The K1 with its visual meshes: in this repository (k1.py setup) or in a cyclo_lab checkout next to it."""
    scene = "third_party/ai_sapiens/ai_sapiens_description/mujoco/k1_rev3/scene.xml"
    for place in (ROOT, ROOT.parent / "cyclo_lab"):
        if (place / scene).is_file():
            return str(place / scene)
    raise SystemExit("The K1's visual meshes are missing: run `python k1.py setup`")


def simulate(args):
    """{clip: (reference states, simulated states, first failed step or None)}; states are (frames, 7 + J)."""
    import torch
    from isaaclab.app import launch_simulation

    dev = args.device
    from mimicnow.checkpoint import build_policy, load_checkpoint

    if args.untrained:
        ck = None
        os.environ.setdefault("MIMICNOW_ROBOT", "k1")
    else:
        ck = load_checkpoint(args.checkpoint, dev)
        if not os.environ["MIMICNOW_ROBOT"].startswith("k1"):
            raise SystemExit("The renderer has the K1's model only")
    from mimicnow import start_state
    from mimicnow.action_prior import ReferenceActionPrior
    from mimicnow.env import TrackingSim, make_sim
    from mimicnow.kinematics import RobotKinematics
    from mimicnow.mdp import MDP, NUM_J
    from mimicnow.motion import MotionLib
    from mimicnow.robot import default_joint_pos_list

    torch.backends.cuda.matmul.allow_tf32 = False
    kin = RobotKinematics(dev)
    motion = MotionLib(args.motion_dir, kin, dev, reserve_gib=1.0)
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev))
    if ck is None:
        prior = ReferenceActionPrior("reference_pd", 0.25).to(dev)
        frames, history, gap = 1, 1, 0.0
        act = lambda hist, goal: prior(torch.zeros(len(goal), NUM_J, device=dev), goal)  # noqa: E731
    else:
        act, frames, history = build_policy(ck, dev)
        gap = ck["args"]["start_gap"]
    names = args.clips or motion.names
    clips = torch.tensor([motion.names.index(n) for n in names], device=dev)
    N, sim_cfg = len(clips), make_sim(dev)
    lengths = motion.clip_len[clips].tolist()
    pose = lambda S: torch.cat((S[0], S[1].flatten(1), S[4]), 1).cpu()  # noqa: E731
    track, failed = [], [None] * N
    with launch_simulation(sim_cfg, {}), torch.no_grad():
        env = TrackingSim(sim_cfg, N, motion, mdp, eval_mode=True)
        if gap:
            start_state.install(env, kin, gap)
        env.done_eval[:] = env.failed_eval[:] = False
        env.reset(torch.arange(N, device=dev), motion.clip_start[clips].clone())
        end, hist, odometer = motion.clip_end[clips], None, None
        if args.odometer:
            from mimicnow.odometer import Odometer

            odometer = Odometer(args.odometer, N, kin, motion, mdp.default_q, dev)
            odometer.reset(torch.arange(N, device=dev), env.state()[0])
        track.append(pose(env.state()))
        for step in range(1, max(lengths)):
            o = mdp.obs(env.state(), env.a_prev, env.xi, env.f)
            if odometer:
                o = odometer.update(o, env.f)
            hist = o.unsqueeze(1).repeat(1, history, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            env.step(act(hist, motion.goal(env.f, frames)))
            env.f = torch.minimum(env.f, end - 1)
            track.append(pose(env.state()))
            for i in range(N):
                if failed[i] is None and bool(env.failed_eval[i]) and step < lengths[i]:
                    failed[i] = step
    track = torch.stack(track, 1)
    out = {}
    for i, (name, n) in enumerate(zip(names, lengths)):
        s = motion.states[motion.clip_start[clips[i]] :][:n].cpu()
        reference = torch.cat((s[:, :12], s[:, 18 : 18 + NUM_J]), 1)
        out[name] = (reference.numpy(), track[i, :n].numpy(), failed[i])
    return out


def video_frames(path, count, first=0):
    """``count`` frames of a video at the motion's rate from frame ``first`` on, fitted into a panel."""
    import numpy as np

    vf = f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2"
    raw = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-ss",
            f"{first / FPS:.3f}",
            "-i",
            str(path),
            "-vf",
            vf,
            "-frames:v",
            str(count),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    return frames[np.minimum(np.arange(count), len(frames) - 1)]


def render(name, reference, simulated, failed, label, scene, path, source_video=None, jobs=1):
    """Write the video; ``jobs`` processes each render one part of it."""
    if jobs == 1:
        return render_part(name, reference, simulated, failed, label, scene, path, source_video, 0, len(reference))
    import multiprocessing

    cuts = [len(reference) * k // jobs for k in range(jobs + 1)]
    parts = [path.with_name(f"{path.stem}.part{k}.mp4") for k in range(jobs)]
    with multiprocessing.get_context("spawn").Pool(jobs) as pool:
        pool.starmap(
            render_part,
            [(name, reference, simulated, failed, label, scene, q, source_video, a, b) for q, a, b in zip(parts, cuts, cuts[1:])],
        )
    listing = path.with_name(f"{path.stem}.parts.txt")
    listing.write_text("".join(f"file '{q.name}'\n" for q in parts))
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(path)],
        check=True,
    )
    for q in (*parts, listing):
        q.unlink()


def render_part(name, reference, simulated, failed, label, scene, path, source_video, first, last):
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from mimicnow.robot import JOINT_NAMES

    model = mujoco.MjModel.from_xml_path(str(scene))
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, H, W)
    adr = [model.jnt_qposadr[model.joint(n).id] for n in JOINT_NAMES]
    root = model.jnt_qposadr[model.joint("floating_base_joint").id]
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 2.9, 145.0, -12.0
    if source_video:  # face the robot, as the camera of a video usually faces the person
        camera.azimuth = 180.0 + float(np.degrees(np.arctan2(reference[0, 6], reference[0, 3])))
    font = ImageFont.load_default(size=26)
    small = ImageFont.load_default(size=22)

    def view(row):
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, row[3:12].astype(np.float64))
        data.qpos[root : root + 3], data.qpos[root + 3 : root + 7], data.qpos[adr] = row[:3], quat, row[12:]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_camlight(model, data)
        camera.lookat[:] = row[0], row[1], 0.7
        renderer.update_scene(data, camera)
        return renderer.render()

    panels = [(f"Reference: {name}", reference)] + ([] if simulated is None else [(f"Physics simulation: {label}", simulated)])
    if source_video:
        panels.insert(0, ("Source video", video_frames(source_video, last - first, first)))
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{len(panels) * W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    for t in range(first, last):
        image = Image.fromarray(np.concatenate([x[t - first] if x.ndim == 4 else view(x[t]) for _, x in panels], 1))
        draw = ImageDraw.Draw(image)
        for k, (text, _) in enumerate(panels):
            draw.text((k * W + 16, 14), text, font=font, fill="white", stroke_width=2, stroke_fill="black")
        draw.text((16, 48), f"{t / FPS:.2f} s", font=small, fill="white", stroke_width=2, stroke_fill="black")
        if failed is not None and t >= failed:
            draw.text(
                ((len(panels) - 1) * W + 16, 48),
                f"FAILED at {failed / FPS:.2f} s",
                font=small,
                fill=(255, 90, 80),
                stroke_width=2,
                stroke_fill="black",
            )
        encoder.stdin.write(np.asarray(image).tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")
    renderer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--saved", action="store_true")
    source.add_argument("--untrained", action="store_true")
    source.add_argument("--preview", action="store_true")
    p.add_argument("--source-video", help="Video the (single) motion was extracted from")
    p.add_argument("--motion-dir", default=str(ROOT / "data/k1_motions/store"))
    p.add_argument("--clips", nargs="+", help="Clip names (default: all)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--odometer", help="Learned odometer (scripts/train_odometer.py): the policy observes its estimate, not the exact position"
    )
    p.add_argument("--label", help="Text over the simulation (default: from the checkpoint)")
    p.add_argument("--scene", help="MuJoCo scene with the K1's visual meshes (default: the one `python k1.py setup` downloads)")
    p.add_argument("--jobs", type=int, default=1, help="Processes that render parts of the video in parallel")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    args.scene = args.scene or find_scene()
    import numpy as np

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.preview:
        import json

        os.environ["MIMICNOW_ROBOT"] = "k1"
        store, row = np.load(Path(args.motion_dir) / "states.npy"), 0
        for clip in json.loads((Path(args.motion_dir) / "library.json").read_text())["motions"]:
            x, row = store[row : row + clip["resampled_frames"]], row + clip["resampled_frames"]
            J = (x.shape[1] - 18) // 2
            path = out / f"{clip['name']}_preview.mp4"
            render(
                clip["name"],
                np.concatenate((x[:, :12], x[:, 18 : 18 + J]), 1),
                None,
                None,
                "",
                args.scene,
                path,
                args.source_video,
                args.jobs,
            )
            print(path)
        return
    label = args.label or ("UNTRAINED (reference PD only)" if args.untrained else f"MimicNow {Path(args.checkpoint or 'final').stem}")
    if args.saved:
        os.environ["MIMICNOW_ROBOT"] = "k1"
        clips = {f.stem: np.load(f) for f in sorted(out.glob("*.npz")) if not args.clips or f.stem in args.clips}
        if not clips:
            raise SystemExit(f"No saved states in {out}")
        runs = {k: (x["reference"], x["simulated"], int(x["failed_step"]) if x["failed_step"] >= 0 else None) for k, x in clips.items()}
    else:
        runs = simulate(args)
        for name, (reference, simulated, failed) in runs.items():
            np.savez(out / f"{name}.npz", reference=reference, simulated=simulated, failed_step=-1 if failed is None else failed)
    for name, (reference, simulated, failed) in runs.items():
        render(name, reference, simulated, failed, label, args.scene, out / f"{name}.mp4", args.source_video, args.jobs)
        print(f"{name}: {'completed' if failed is None else f'failed at {failed / FPS:.2f} s'} -> {out / f'{name}.mp4'}", flush=True)


if __name__ == "__main__":
    main()
