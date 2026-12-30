#!/usr/bin/env python3
"""Motion capture of a person -> K1 motion store, training config and preview video, in one command (python k1.py mocap roll).

    MIMICNOW_ROBOT=k1 .venv/bin/python tools/mocap/mocap_to_k1.py roll --name roll

Reads tools/mocap/recipes/<recipe>.yaml: which passages of which recordings, and when the body is in the air or on the floor. Downloads the
recordings (some MB, no account), joins the passages (human.py) and fits the K1 to them (fit_k1.py, about a minute on the CPU).
Everything lands in data/k1_motions/<name>/; the training config is configs/k1_<name>.yaml.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/mocap"), str(ROOT / "tools/video")]
from human import FPS, compose, load, stretch  # noqa: E402


def recordings(recipe, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, *_ in recipe["passages"]:
        path = folder / Path(name).name
        if not path.exists():
            print(f"downloading {name}", flush=True)
            with urllib.request.urlopen(f"{recipe['source']}/{name}", timeout=60) as reply:
                path.write_bytes(reply.read())
        yield load(path)


def fit(job):
    """One version of the motion for the K1, in a process of its own."""
    motion, factor, recipe, path, threads = job
    import torch

    torch.set_num_threads(threads)
    from fit_k1 import Body, Fit

    task = Fit(stretch(motion, factor), Body(), *([factor * t for t in recipe[k]] for k in ("flight", "rolling")))
    task.solve()
    rows, lines = task.result()
    np.savetxt(path, rows, delimiter=",", fmt="%.6f")
    return "".join(f"{path.stem}: {line}\n" for line in lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recipe", choices=sorted(f.stem for f in (ROOT / "tools/mocap/recipes").glob("*.yaml")))
    p.add_argument("--name", required=True)
    p.add_argument("--threads", type=int, default=6, help="Threads per version of the motion")
    args = p.parse_args()
    out = ROOT / "data/k1_motions" / args.name
    if (out / "library.json").exists():
        p.error(f"{out} already holds a motion: choose another --name")
    recipe = yaml.safe_load((ROOT / f"tools/mocap/recipes/{args.recipe}.yaml").read_text())
    motion = compose(list(recordings(recipe, out / "recordings")), [frames for _, *frames in recipe["passages"]], recipe["hold"])
    print(f"{args.name}: {len(motion) / FPS:.1f} s; fitting the K1 to {len(recipe['versions'])} versions, about a minute", flush=True)
    files = [out / f"{args.name}{ending}.csv" for ending in recipe["versions"]]
    jobs = [(motion, factor, recipe, path, args.threads) for factor, path in zip(recipe["versions"].values(), files)]
    with ProcessPoolExecutor(len(jobs), multiprocessing.get_context("spawn")) as pool:
        print("".join(pool.map(fit, jobs)), end="", flush=True)
    robot = os.environ.setdefault("MIMICNOW_ROBOT", "k1")
    command = [sys.executable, ROOT / "tools/prepare_k1.py", "--motions", *files, "--csv-fps", FPS, "--arm-gap", 0.01, "--store", out]
    subprocess.run([str(c) for c in (*command, "--taxonomy", ROOT / f"configs/curricula/k1_{args.name}.json")], cwd=ROOT, check=True)
    from video_to_k1 import write_config

    config = write_config(args.name, out, f"motion from motion capture by tools/mocap/mocap_to_k1.py ({args.recipe})")
    config.write_text(config.read_text().replace("\nrobot: k1\n", f"\nrobot: {robot}\n"))
    preview = [sys.executable, ROOT / "scripts/record_video.py", "--preview", "--motion-dir", out, "--out-dir", out, "--jobs", 4]
    subprocess.run([str(c) for c in preview], cwd=ROOT, check=True)
    print(f"config: {config}")


if __name__ == "__main__":
    main()
