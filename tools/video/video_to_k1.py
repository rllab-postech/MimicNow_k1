#!/usr/bin/env python3
"""Video of a person -> K1 motion store, training config and preview video, in one command.

    .venv/bin/python tools/video/video_to_k1.py clip.mp4 --name my_dance [--start 0 --duration 10] [--camera-mode static]

Steps: gem_motion.py (GEM-X 1.1: body motion of one person, contact clean-up), export_soma.py, retarget_k1.py, fit_arms.py,
measure_jumps.py (fixed camera only), tools/prepare_k1.py.
Everything lands in data/k1_motions/<name>/; the training config is configs/k1_<name>.yaml. Look at the preview before
training: it shows the video next to the K1's reference motion. Installation: tools/video/README.md.
"""

import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

# Added to the config. root_feedback stays off: the real robot's software has no position to feed it (k1.py train --know-position).
EXTRA = """

# Livelier hops: tighter velocity tolerance, half the penalty on action changes
reward_linvel_std: 0.5
reward_action_rate: -0.05
"""
SEGMENT, OVERLAP = 58.0, 3.0  # seconds; GEM-X takes at most 60 s at once
ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video"), p.add_argument("--name", required=True)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument(
        "--duration",
        type=float,
        help="Seconds (default: to the end); more than 58 s are extracted in overlapping segments",
    )
    p.add_argument(
        "--crop",
        help="Region of the picture to use, W:H:X:Y (cut away black bars: the camera model needs the real picture)",
    )
    p.add_argument(
        "--person", type=float, help="x position [px, after --crop] of the person to follow (default: the tallest one)"
    )
    p.add_argument(
        "--track",
        help="Boxes of the person from track_person.py, made on the same (uncut, uncropped) video; not with --crop",
    )
    p.add_argument(
        "--jobs", type=int, default=3, help="Segments extracted at the same time (about 10 GB of GPU memory each)"
    )
    p.add_argument(
        "--camera-mode", default="static", choices=("static", "background"), help="background: slowly moving camera"
    )
    p.add_argument("--lowest", type=float, help="Keep the pelvis above this height [m]; 0.6 turns kneeling into a lunge on both feet")
    p.add_argument("--bridge", nargs="+", metavar="START:END", help="Replace these passages [s] by smooth transitions")
    p.add_argument("--no-hops", action="store_true", help="The motion has no jumps (steps of a dance can look like hops)")
    p.add_argument(
        "--home", default=str(Path.home() / "k1-motion"), help="Directory of GEM-X-nvlabs and GEM-X (retargeter)"
    )
    args = p.parse_args()
    if args.track and args.crop:
        p.error("--track boxes refer to the whole picture: leave out --crop")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        p.error("--name: letters, digits, _ and - only")
    video, out = Path(args.video).resolve(strict=True), ROOT / "data/k1_motions" / args.name
    if (out / "library.json").exists():
        p.error(f"{out} already holds a motion; use another --name")
    out.mkdir(parents=True, exist_ok=True)
    gem = Path(args.home) / "GEM-X-nvlabs"
    retargeter = Path(args.home) / "GEM-X/third_party/soma-retargeter"
    clip = out / "source.mp4"
    cut = ["-ss", str(args.start)] + (["-t", str(args.duration)] if args.duration else [])
    raw, csv = out / f"{args.name}_umr.csv", out / f"{args.name}.csv"

    def run(title, command, cwd=ROOT, **env):
        print(f"== {title}", flush=True)
        log = out / "log.txt"
        with log.open("a") as f:
            code = subprocess.run(
                [str(c) for c in command], cwd=cwd, env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT
            ).returncode
        if code:
            sys.exit(
                f"{title} failed (exit code {code}); last lines of {log}:\n"
                + "\n".join(log.read_text(errors="replace").splitlines()[-15:])
            )

    run(
        "cut the clip",
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            *cut,
            "-i",
            video,
            *(["-vf", f"crop={args.crop}"] if args.crop else []),
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            clip,
        ],
    )
    length = float(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(clip)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    count = 1 if length <= SEGMENT else math.ceil((length - OVERLAP) / (SEGMENT - OVERLAP))
    span = (length - OVERLAP) / count + OVERLAP if count > 1 else length
    starts = [round(k * (span - OVERLAP) * 30) / 30 for k in range(count)]
    motions = [out / f"motion_{k}.pt" for k in range(count)]
    print(f"== extract the motion (GEM-X), {count} segment(s) of {span:.1f} s", flush=True)
    # Person detection on the GPU when onnxruntime-gpu is installed next to GEM-X (README.md); otherwise on the CPU, slower.
    config, env = gem / "weights/body_video_native77.yaml", {**os.environ, "OMP_NUM_THREADS": "6"}
    gpu_runtime = Path(args.home) / "ort-gpu"
    if gpu_runtime.exists():
        env["PYTHONPATH"] = str(gpu_runtime)
        config = gem / "weights/body_video_native77_gpu.yaml"
        config.write_text(
            (gem / "weights/body_video_native77.yaml").read_text().replace("  device: cpu", "  device: cuda")
        )
    if args.person is not None:
        env["GEM_PERSON"] = str(args.person)
    if args.track:
        env["GEM_TRACK"] = str(Path(args.track).resolve(strict=True))
    todo, running = list(range(count)), {}
    while todo or running:
        while todo and len(running) < args.jobs:
            k = todo.pop(0)
            running[k] = subprocess.Popen(
                [
                    str(c)
                    for c in (
                        gem / ".venv/bin/python",
                        TOOLS / "gem_motion.py",
                        "motion-video",
                        "--task",
                        "body",
                        "--input",
                        clip,
                        "--config",
                        config,
                        "--start",
                        starts[k],
                        "--duration",
                        min(span, length - starts[k] - 0.07),
                        "--camera-mode",
                        args.camera_mode,
                        "--device",
                        "cuda",
                        "--postprocess",
                        "--soma-assets",
                        gem / "assets/soma",
                        "--output",
                        motions[k],
                    )
                ],
                cwd=gem,
                env={**env, "GEM_TRACK_START": str(args.start + starts[k])},
                stdout=(out / f"log_{k}.txt").open("w"),
                stderr=subprocess.STDOUT,
            )
        time.sleep(1)
        for k in [k for k, job in running.items() if job.poll() is not None]:
            if running.pop(k).returncode:
                for job in running.values():
                    job.terminate()
                sys.exit(
                    f"segment {k} failed:\n"
                    + "\n".join((out / f"log_{k}.txt").read_text(errors="replace").splitlines()[-15:])
                )
            print(
                f"   segment {k} done:",
                *[
                    x
                    for x in (out / f"log_{k}.txt").read_text(errors="replace").splitlines()
                    if x.startswith("person ")
                ],
                flush=True,
            )
    run(
        "export joint frames",
        [
            gem / ".venv/bin/python",
            TOOLS / "export_soma.py",
            out / "soma.npz",
            *motions,
            "--starts",
            *starts,
            "--soma-assets",
            gem / "assets/soma",
        ],
        cwd=gem,
    )
    run(
        "retarget to the K1",
        [retargeter / ".venv/bin/python", TOOLS / "retarget_k1.py", out / "soma.npz", raw],
        cwd=retargeter,
    )
    run("solve the arms", [sys.executable, TOOLS / "fit_arms.py", out / "soma.npz", raw, csv])
    taxonomy = f"configs/curricula/k1_{args.name}.json"
    train = out / "train" if length > 20 else out  # a long motion is trained in overlapping clips and evaluated whole
    prepare = [
        sys.executable,
        ROOT / "tools/prepare_k1.py",
        "--motions",
        csv,
        "--csv-fps",
        "30",
        "--ground",
        "--smooth-hz",
        "6",
    ]
    jobs = [["--store", out, "--taxonomy", ROOT / taxonomy]]
    if args.lowest:
        prepare += ["--lowest", args.lowest]
    if args.bridge:
        prepare += ["--bridge", *args.bridge]
    if args.no_hops:  # both feet are never off the floor for long: a longer gap is an error of the extraction
        prepare += ["--flight", "0.3"]
    elif args.camera_mode == "static":  # with a fixed camera the height of hops can be read off the picture
        run(
            "measure hops",
            [
                sys.executable,
                TOOLS / "measure_jumps.py",
                out / "soma.npz",
                out / "lift.npz",
                *motions,
                "--starts",
                *starts,
            ],
        )
        prepare += ["--lift", out / "lift.npz"]
    if train != out:
        jobs.append(["--store", train, "--taxonomy", ROOT / taxonomy, "--split", "12"])
    for job in jobs:
        if subprocess.run([str(c) for c in (*prepare, *job)], cwd=ROOT, env={**os.environ, "MIMICNOW_ROBOT": "k1"}).returncode:
            sys.exit("preparing the store failed")
    text = (ROOT / "configs/mimicnow_k1.yaml").read_text()
    text = re.sub(r"(?m)^motion_dir: .*", f"motion_dir: {train.relative_to(ROOT)}", text)
    text = re.sub(r"(?m)^adaptive_actor_taxonomy: .*", f"adaptive_actor_taxonomy: {taxonomy}", text)
    body = text[text.index("robot: k1") :]
    # Hands on hips and swinging arms: a larger distance between the bodies than the two dances need, at a higher cost.
    for key, value in (("admissible_cost", 0.3), ("admissible_margin", 0.02), ("admissible_floor", 0.02)):
        body = re.sub(rf"(?m)^{key}: .*", f"{key}: {value}", body)
    body = body.rstrip() + EXTRA
    config = ROOT / f"configs/k1_{args.name}.yaml"
    config.write_text(
        f"# K1 Rev.3, motion extracted from a video by tools/video/video_to_k1.py ({video.name}); values of configs/mimicnow_k1.yaml.\n{body}"
    )
    run(
        "render the preview",
        [
            sys.executable,
            ROOT / "scripts/record_video.py",
            "--preview",
            "--motion-dir",
            out,
            "--source-video",
            clip,
            "--out-dir",
            out,
        ],
    )
    run("write ROBOTIS's motion files", [sys.executable, ROOT / "tools/motion_to_npz.py", out, "--out-dir", out / "robotis"])
    print(f"preview: {out / (csv.stem + '_preview.mp4')}\nconfig:  {config}")


if __name__ == "__main__":
    main()
