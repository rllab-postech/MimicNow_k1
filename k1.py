#!/usr/bin/env python3
"""MimicNow on the ROBOTIS AI Sapiens K1, one command per step.

    python k1.py check                              is this computer ready?
    python k1.py setup [--video]                    download the K1's meshes; --video: also the tools for motions from videos
    python k1.py demo                               play the trained dances -> runs/k1_demo/*.mp4
    python k1.py video clip.mp4 --name my_dance     person video -> K1 motion, with a preview to look at
    python k1.py mocap roll                         motion capture -> K1 motion: run, dive roll, run (no video needed)
    python k1.py train my_dance [--minutes 45]      train, evaluate and record a video ("dance": the two dances of ROBOTIS)
    python k1.py train my_dance --continue          train the newest policy further, for example after a change of the config
    python k1.py play my_dance                      record the newest policy of a motion again
    python k1.py export my_dance                    write the files for the robot and test them in MuJoCo with delays, noise and pushes
    python k1.py deploy my_dance --host ROBOT       copy, install, build and check them on the robot, which does not move
    python k1.py train my_dance --know-position     simulation only: the policy observes its position and stays in place
    python k1.py odometer my_dance                  for such a policy: estimate the position from the robot's own sensors, measure the drift

Every command prints the scripts it runs; they have more options. Guides: README.md, docs/GUIDE_ko.md and docs/ROBOT_ko.md (Korean).
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv/bin/python"
MESHES = "ai_sapiens_description/mujoco/k1_rev3", "ai_sapiens_description/meshes/k1_rev3"
AI_SAPIENS_COMMIT = "4e5a39a03630d2328d2bfb94a2ccb3821a55e2ce"
VIDEO_HOME = Path.home() / "k1-motion"


def run(*command, **env):
    command = [str(c) for c in command]
    shown = [c.replace(f"{ROOT}/", "") for c in command]
    print("\n$ " + " ".join([*(f"{k}={v}" for k, v in env.items()), *shown]), flush=True)
    code = subprocess.run(command, cwd=ROOT, env={**os.environ, **env}).returncode
    if code:
        sys.exit(f"\nThis step failed (exit code {code}): {' '.join(shown)}")


def script(path, *args, **options):
    """Run a script of this repository; options are its --options, True for one without a value."""
    flags = []
    for name, value in options.items():
        values = [] if value is True else value if isinstance(value, (list, tuple)) else [value]
        flags += [f"--{name.replace('_', '-')}", *values]
    run(PYTHON, path, *args, *flags, MIMICNOW_ROBOT="k1")


def have_meshes():
    return any(
        (p / "ai_sapiens" / MESHES[0] / "scene.xml").is_file() for p in (ROOT / "third_party", ROOT.parent / "cyclo_lab/third_party")
    )


class Motion:
    """Where the files of a motion are."""

    def __init__(self, name):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            sys.exit("Motion names: letters, digits, _ and - only")
        self.name, self.dance = name, name == "dance"
        self.store = ROOT / "data/k1_motions" / ("store" if self.dance else name)
        self.config = ROOT / "configs" / ("mimicnow_k1.yaml" if self.dance else f"k1_{name}.yaml")
        self.source = self.store / "source.mp4"

    def prepare(self):
        if self.dance and not (self.store / "library.json").exists():
            files = [ROOT / f"data/k1_dances/dance{i}.npz" for i in (1, 2)]
            script("tools/prepare_k1.py", motions=files)
        self.correct()
        if not (self.store / "library.json").exists() or not self.config.exists():
            sys.exit(f"There is no motion {self.name!r}. Make it with: python k1.py video clip.mp4 --name {self.name}")

    def correct(self):
        """Motions made before 30 December 2026 may ask for more speed than the motors have or put the hands into the body: correct them, once."""
        library = self.store / "library.json"
        if not library.exists() or {"speed_limit", "arm_gap"} <= json.loads(library.read_text()).keys():
            return
        print("This motion was made without the speed limit or the arm clearance: adding them")
        taxonomy = ROOT / f"configs/curricula/{'k1_categories' if self.dance else 'k1_' + self.name}.json"
        train = self.store / "train"
        if train.exists():  # first, as it is cut from the motion that the second call replaces
            script("tools/prepare_k1.py", motions=self.store, store=train, taxonomy=taxonomy, split=12)
            taxonomy = self.store / "taxonomy.json"
        script("tools/prepare_k1.py", motions=self.store, store=self.store, taxonomy=taxonomy)

    def runs(self):
        """Finished runs, oldest first."""
        found = [
            p.parent
            for p in ROOT.glob(f"runs/k1_{self.name}*/final.pt")
            if re.fullmatch(rf"k1_{re.escape(self.name)}(-\d+)?", p.parent.name)
        ]
        return sorted(found, key=lambda p: (p / "final.pt").stat().st_mtime)

    def newest(self, position=None):
        """The newest run; position=True or False: only policies that do or do not observe their position."""
        found = [
            r for r in self.runs() if position is None or position == bool(json.loads((r / "args.json").read_text()).get("root_feedback"))
        ]
        if not found and self.runs() and position:
            sys.exit(f"No policy of {self.name!r} observes its position. Train one: python k1.py train {self.name} --know-position")
        if not found and self.runs():
            sys.exit(
                f"No policy of {self.name!r} runs on the robot (they need to know their position). Train one: python k1.py train {self.name}"
            )
        if not found:
            sys.exit(f"{self.name!r} is not trained yet: python k1.py train {self.name}")
        return found[-1]

    def run_config(self, run_dir, position, start=None):
        """The config of a run. The position is an input only on request: a real robot does not know it (older configs have it on).
        ``start``: the checkpoint to continue from."""
        text = re.sub(r"(?m)^(root_feedback|reward_root_pos_std):.*\n?", "", self.config.read_text())
        if position:
            text = (
                text.rstrip()
                + "\n\n# Observe the horizontal offset to the reference, up to 0.3 m\nroot_feedback: 0.3\nreward_root_pos_std: 0.15\n"
            )
        if not self.dance:  # older configs keep the hands only 1 cm away from the body, at a lower cost
            for key, value in (("admissible_cost", 0.3), ("admissible_margin", 0.02), ("admissible_floor", 0.02)):
                text = re.sub(rf"(?m)^{key}: (0\.1|0\.01)\b.*", f"{key}: {value}", text)
        if "reward_joint_speed:" not in text:  # older configs
            text = text.rstrip() + "\n\n# Joints faster than 80% of their motor's speed limit cost reward\nreward_joint_speed: 10.0\n"
        if not self.dance and "state_t1_max_s:" not in text and len(json.loads((self.store / "library.json").read_text())["motions"]) <= 2:
            text = (
                text.rstrip()
                + "\n\n# One or two clips that stay hard: the learning rate comes down after 12 minutes at the latest\nstate_t1_max_s: 720\n"
            )
        if start:  # world model and critic start anew: they learn first, then the policy changes at a quarter of the usual rate
            settings = dict(init_policy=start, wm_only_iters=700, critic_only_iters=300, policy_lr=1.5e-4, state_t1_max_s=420)
            text = re.sub(rf"(?m)^({'|'.join(settings)}):.*\n?", "", text).rstrip() + "\n\n# Continue from a trained policy\n"
            text += "".join(f"{k}: {v}\n" for k, v in settings.items())
        path = run_dir.with_name(run_dir.name + ".yaml")
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        return path

    def new_run(self):
        """runs/k1_<name>, or the next free runs/k1_<name>-2, -3, ..."""
        path, n = ROOT / f"runs/k1_{self.name}", 1
        while path.exists():
            n += 1
            path = ROOT / f"runs/k1_{self.name}-{n}"
        return path


def record(checkpoint, motion, out, *options):
    """Videos of a policy in ``out``; checkpoint None: of the states that the evaluation saved there."""
    source = ["--source-video", motion.source] if motion.source.exists() else []
    jobs = max(min((os.cpu_count() or 2) // 4, 5), 1)
    what = ["--checkpoint", checkpoint, "--motion-dir", motion.store] if checkpoint else ["--saved"]
    script("scripts/record_video.py", *what, *source, *options, out_dir=out, jobs=jobs)
    print("\nVideos:", *sorted(str(p.relative_to(ROOT)) for p in Path(out).glob("*.mp4")), sep="\n  ")


def check(args):
    ok = True

    def item(good, text, fix="", needed=True):
        nonlocal ok
        ok &= good or not needed
        print(f"[{'ok' if good else 'MISSING' if needed else 'optional'}] {text}" + ("" if good or not fix else f"\n     -> {fix}"))

    gpu = (
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"], capture_output=True, text=True)
        if shutil.which("nvidia-smi")
        else None
    )
    works = gpu is not None and gpu.returncode == 0
    item(
        works,
        "NVIDIA GPU: " + (gpu.stdout.strip().replace("\n", "; ") if works else "nvidia-smi does not work"),
        "install the NVIDIA driver; with Secure Boot its kernel module must be signed by a trusted key (see docs/GUIDE_ko.md)",
    )
    item(PYTHON.exists(), "Python environment .venv", "tools/setup_env.sh")
    if PYTHON.exists() and works:
        torch = subprocess.run([PYTHON, "-c", "import torch, isaaclab; assert torch.cuda.is_available()"], capture_output=True, text=True)
        item(torch.returncode == 0, "PyTorch sees the GPU, Isaac Lab is installed", (torch.stderr.strip().splitlines() or [""])[-1])
    for tool in ("ffmpeg", "git", "gcc"):
        item(shutil.which(tool) is not None, tool, f"sudo apt install {tool}")
    item(have_meshes(), "K1 meshes for the videos", "python k1.py setup")
    tools = (VIDEO_HOME / "GEM-X-nvlabs/.venv").exists() and (VIDEO_HOME / "GEM-X/third_party/soma-retargeter/.venv").exists()
    item(tools, "tools for motions from videos", "python k1.py setup --video   (about 16 GB)", needed=False)
    free = shutil.disk_usage(ROOT).free / 1e9
    item(free > 20, f"free disk space: {free:.0f} GB", "at least 20 GB, 40 GB with the video tools")
    sys.exit(0 if ok else 1)


def setup(args):
    if not PYTHON.exists():
        sys.exit("First install the Python environment: tools/setup_env.sh")
    if not have_meshes():
        target = ROOT / "third_party/ai_sapiens"
        run("git", "clone", "-q", "--filter=blob:none", "--no-checkout", "https://github.com/ROBOTIS-GIT/ai_sapiens.git", target)
        run("git", "-C", target, "sparse-checkout", "set", *MESHES)
        run("git", "-C", target, "checkout", "-q", AI_SAPIENS_COMMIT, GIT_LFS_SKIP_SMUDGE="1")
        script("tools/video/fetch_lfs.py", target, "ROBOTIS-GIT/ai_sapiens", *MESHES)
    if args.video:
        run("tools/video/setup.sh")
    print("\nReady. Try: python k1.py demo")


def demo(args):
    motion = Motion("dance")
    motion.prepare()
    record(ROOT / "checkpoints/k1_dance.pt", motion, ROOT / "runs/k1_demo", "--label", "MimicNow")


def video(args, rest):
    script("tools/video/video_to_k1.py", args.clip, *rest, name=args.name)
    print(f"\nLook at the preview first. If the motion is right: python k1.py train {args.name}")


def mocap(args):
    script("tools/mocap/mocap_to_k1.py", args.recipe, name=args.name or args.recipe)
    print(f"\nLook at the preview first. If the motion is right: python k1.py train {args.name or args.recipe}")


def train(args):
    if args.robot and args.know_position:
        sys.exit("--robot and --know-position exclude each other")
    motion = Motion(args.name)
    motion.prepare()
    start = args.start and (Path(args.start).resolve() if args.start != "newest" else robot_files(motion)[0])
    if args.start == "newest" and args.know_position:
        start = motion.newest(position=True) / "final.pt"
    if start and not start.is_file():
        sys.exit(f"There is no policy {start}")
    minutes = args.minutes or (25 if start else 30 if motion.dance else 45)
    out = motion.new_run()
    config = motion.run_config(out, args.know_position, start)
    script(
        "scripts/train.py", config=config, run_dir=out, cache_dir="runs/code_cache", max_wall_seconds=round(60 * minutes), seed=args.seed
    )
    result = out / "evaluation.json"
    script("scripts/evaluate.py", checkpoint=out / "final.pt", motion_dir=motion.store, output=result, states_dir=out / "videos")
    record(None, motion, out / "videos")
    print("\nScore over the whole motion (1 is perfect):")
    for name, r in json.loads(result.read_text())["per_clip_precise"].items():
        end = f"FELL after {r['first_failure_seconds']:.1f} s" if r["failed"] else "completed"
        print(f"  {name}: {end}, score {r['norm_return']:.3f}, body position error {100 * r['body_position_rmse_m']:.1f} cm")
    print(
        f"\nThis policy observes its position: simulation only. Next: python k1.py odometer {motion.name}"
        if args.know_position
        else f"\nFiles for the real robot: python k1.py export {motion.name}"
    )


def robot_files(motion):
    """The newest policy that a robot can use, and the folder of its files for the robot."""
    checkpoint = motion.newest(position=False) / "final.pt" if motion.runs() or not motion.dance else ROOT / "checkpoints/k1_dance.pt"
    return checkpoint, checkpoint.parent / "robot" if checkpoint.parent.name.startswith("k1_") else ROOT / "runs/k1_demo/robot"


def export(args):
    motion = Motion(args.name)
    motion.prepare()
    checkpoint, out = robot_files(motion)
    script("scripts/export_robot_policy.py", checkpoint=checkpoint, motion_dir=motion.store, name=motion.name, out_dir=out)
    folder = out / f"mimic/rllab_{motion.name}"
    seconds = max(sum(1 for _ in open(f)) for f in (folder / "params").glob("*.csv")) / 50
    robots = min(1.0, max(30 / seconds, 0.25))  # motions of minutes: fewer robots per case
    print("\nTesting the exported files in MuJoCo" + (" (some minutes)" if seconds > 30 else ""))
    script("scripts/test_robot_policy.py", folder, robots=round(robots, 2), video=True)
    print(
        f"\nFiles for the robot: {out.relative_to(ROOT)}\nPut them on the K1: python k1.py deploy {motion.name} --host root@k1-SERIAL.local   (docs/ROBOT_ko.md; start on the gantry)"
    )


def deploy(args):
    motion = Motion(args.name)
    motion.prepare()
    checkpoint, out = robot_files(motion)
    policy = out / f"mimic/rllab_{motion.name}/exported/policy.onnx"
    tested = {p.stem for p in policy.parents[1].glob("params/*.csv")} <= {p.stem[5:] for p in out.glob("test_*.json")}
    if not (args.check or args.remove) and not (tested and policy.exists() and policy.stat().st_mtime >= checkpoint.stat().st_mtime):
        print(f"{motion.name!r} is not exported and tested yet, or was trained again since:")
        export(args)
    elif not policy.exists():
        sys.exit(f"{motion.name!r} is not exported: python k1.py export {motion.name}")
    for tool in ("deploy", "install"):  # the newest version, also for files exported earlier
        shutil.copyfile(ROOT / f"tools/{tool}_robot_policy.py", out / f"{tool}.py")
    options = [*(["--check"] if args.check else []), *(["--remove"] if args.remove else [])]
    run(sys.executable, out / "deploy.py", "--host", args.host, "--container", args.container, *options)


def play(args):
    motion = Motion(args.name)
    motion.prepare()
    out = motion.newest(position=True if args.odometer else None)
    odometer = out / "odometer/odometer.pt"
    if args.odometer and not odometer.exists():
        sys.exit(f"No odometer yet: python k1.py odometer {args.name}")
    record(
        out / "final.pt",
        motion,
        out / ("videos_odometer" if args.odometer else "videos"),
        *(["--odometer", odometer] if args.odometer else []),
    )


def odometer(args):
    motion = Motion(args.name)
    motion.prepare()
    run_dir = motion.newest(position=True)
    out = run_dir / "odometer"
    out.mkdir(exist_ok=True)
    policy = ["--checkpoint", run_dir / "final.pt", "--motion-dir", motion.store]
    tool = [PYTHON, "scripts/train_odometer.py"]
    # Second round: data of the robot as the first estimate makes it move.
    run(*tool, "collect", *policy, "--output", out / "data_1.pt")
    run(*tool, "fit", "--data", out / "data_1.pt", "--steps", 4000, "--output", out / "first.pt")
    run(*tool, "collect", *policy, "--odometer", out / "first.pt", "--output", out / "data_2.pt")
    run(*tool, "fit", "--data", out / "data_1.pt", out / "data_2.pt", "--steps", 9000, "--output", out / "odometer.pt")
    for name in ("data_1.pt", "data_2.pt", "first.pt"):
        (out / name).unlink()
    script("scripts/evaluate_odometer.py", *policy, odometer=out / "odometer.pt", output=out / "drift.json")
    print(f"\nVideo with the odometer: python k1.py play {args.name} --odometer")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
    sub.add_parser("check", help="is this computer ready?").set_defaults(go=check)
    c = sub.add_parser("setup", help="download the K1's meshes and, with --video, the video tools")
    c.add_argument("--video", action="store_true")
    c.set_defaults(go=setup)
    sub.add_parser("demo", help="play the trained dances").set_defaults(go=demo)
    c = sub.add_parser(
        "video",
        help="person video -> K1 motion; further options go to tools/video/video_to_k1.py (--start, --duration, --crop, --person, ...)",
    )
    c.add_argument("clip")
    c.add_argument("--name", required=True)
    c = sub.add_parser("mocap", help="motion capture -> K1 motion")
    c.add_argument("recipe", help="a file of tools/mocap/recipes, without .yaml")
    c.add_argument("--name", help="Name of the motion (default: the recipe's)")
    c.set_defaults(go=mocap)
    c = sub.add_parser("train", help="train, evaluate and record a video")
    c.add_argument("name")
    c.add_argument("--minutes", type=float, help="Training time (default: 45; dance: 30; --continue: 25)")
    c.add_argument(
        "--continue",
        dest="start",
        nargs="?",
        const="newest",
        metavar="CHECKPOINT",
        help="Start from a trained policy: the newest of this motion, or this .pt file",
    )
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(go=train)
    c.add_argument(
        "--know-position",
        action="store_true",
        help="Observe the position: stays in place over long motions, but cannot be exported to the real robot",
    )
    c.add_argument("--robot", action="store_true", help=argparse.SUPPRESS)  # the default now; kept for older instructions
    c = sub.add_parser("export", help="files for the real robot, tested in MuJoCo")
    c.add_argument("name")
    c.set_defaults(go=export)
    c = sub.add_parser("deploy", help="put the files on the robot, build and check them; the robot does not move")
    c.add_argument("name")
    c.add_argument("--host", required=True, help="root@k1-SERIAL.local, or local for the ai_sapiens container of this computer")
    c.add_argument("--container", default="ai_sapiens")
    c.add_argument("--check", action="store_true", help="Only look whether the robot is ready, change nothing")
    c.add_argument("--remove", action="store_true", help="Take the policy off the robot")
    c.set_defaults(go=deploy)
    c = sub.add_parser("play", help="record the newest policy of a motion")
    c.add_argument("name")
    c.add_argument("--odometer", action="store_true", help="With the position from the odometer")
    c.set_defaults(go=play)
    c = sub.add_parser("odometer", help="train the odometer of the newest policy and measure the drift")
    c.add_argument("name")
    c.set_defaults(go=odometer)
    args, rest = p.parse_known_args()
    if args.command == "video":
        return video(args, rest)
    if rest:
        p.error(f"unknown arguments: {' '.join(rest)}")
    args.go(args)


if __name__ == "__main__":
    main()
