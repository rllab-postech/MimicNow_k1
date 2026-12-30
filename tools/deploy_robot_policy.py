#!/usr/bin/env python3
"""Put the exported policies of this folder on the K1: copy, install, build and check, in one command. The robot does not move.

    python3 deploy.py --host root@k1-SERIAL.local            # over the network; the serial number is on the back of the robot
    python3 deploy.py --host local                           # the ai_sapiens container of this computer (ROBOTIS's simulation)
    python3 deploy.py --host root@k1-SERIAL.local --check    # only look whether everything is ready, change nothing
    python3 deploy.py --host root@k1-SERIAL.local --remove   # take the policies off again

Needs Python 3.8 and ssh here, and ROBOTIS's running "ai_sapiens" container there. It works from any computer that reaches the robot: copy this folder there.

It refuses to work while ai_sapiens_sim2real runs, because that program may be holding the robot up, and it never stops or starts ROBOTIS's
services. The check loads the configuration and all policies with the real program, with its command output off and cut off from the robot's
topics. If a step fails, the previous configuration and policies are put back.
"""

import argparse
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = Path(__file__).resolve().parent
OLDEST, TESTED = (0, 5, 0), (0, 8, 1)  # versions of ai_sapiens_sim2real: first with BlinkMimic policies, last one tried
GUIDE = "https://github.com/rllab-postech/MimicNow_k1/blob/k1/docs/ROBOT_ko.md"
STOPPED = 3  # exit code of the part on the robot
LOADED = "configuration, policy assets, and ONNX models are ready"  # what ai_sapiens_sim2real says when every policy is loaded


# ---------------------------------------------------------------- on the robot, inside the container


class Failed(Exception):
    pass


class Robot:
    def __init__(self, args):
        self.args = args
        self.workspace = Path(os.environ.get("COLCON_WS", "/root/ros2_ws"))
        self.source = self.workspace / "src/ai_sapiens"
        self.package = self.source / "ai_sapiens_sim2real"
        self.config = self.package / "config/k1_config.yaml"
        self.assets = self.package / "assets/k1/mimic"
        self.setup = f"source /opt/ros/{os.environ.get('ROS_DISTRO', 'jazzy')}/setup.bash"
        self.log = Path(tempfile.gettempdir()) / "rllab_deploy.log"

    def say(self, text):
        """Goes on when the connection is lost, so that a half-finished installation does not stay behind."""
        with open(self.log, "a") as f:
            f.write(text + "\n")
        try:
            print(text, flush=True)
        except OSError:
            os.dup2(os.open(os.devnull, os.O_WRONLY), 1)

    def shell(self, command, limit, until=None, **env):
        """Run a command, its output into the log; until: stop it as soon as this text appears. Returns exit code and output."""
        with tempfile.TemporaryFile("w+") as out:
            p = subprocess.Popen(
                ["bash", "-c", command],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                env={**os.environ, **env},
                start_new_session=True,
            )
            end, text = time.time() + limit, ""
            while True:
                code = p.poll()
                out.seek(0)
                text = out.read()
                if code is not None or (until and until in text) or time.time() > end:
                    break
                time.sleep(0.3)
            for sig, wait in ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):  # also what the command has started
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    break
                stop = time.time() + wait
                while time.time() < stop:
                    p.poll()
                    try:
                        os.killpg(p.pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.1)
        with open(self.log, "a") as f:
            f.write(f"$ {command}\n{text}\n")
        return (code if code is not None else -1), text

    def running(self):
        found = []
        for p in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                words = p.read_bytes().decode(errors="replace").split("\0")
            except OSError:
                continue
            names = {Path(w).name for w in words[:4]}
            if names & {"ai_sapiens_sim2real_node", "colcon"} or "ai_sapiens_sim2real.launch.py" in words:
                found.append(" ".join(words).strip()[:100])
        return found

    def look(self):
        if not self.config.is_file():
            raise Failed(f"{self.config} not found: is this ROBOTIS's ai_sapiens container?")
        version = re.search(r"<version>\s*([\d.]+)", (self.package / "package.xml").read_text())[1]
        number = tuple(int(x) for x in version.split("."))
        if number < OLDEST:
            raise Failed(f"ai_sapiens_sim2real {version} is too old: {'.'.join(map(str, OLDEST))} or newer is needed")
        self.say(
            f"[ok] ai_sapiens_sim2real {version}"
            + ("" if number <= TESTED else f"   (newer than {'.'.join(map(str, TESTED))}, the last version tried)")
        )
        if shutil.disk_usage(str(self.package)).free < 500e6:
            raise Failed("less than 500 MB of free disk space")
        busy = self.running()
        if busy:
            raise Failed(
                "the robot program (or a build) is running:\n     " + "\n     ".join(busy) + "\n"
                "     It may be holding the robot up. Hang the K1 on the gantry, stop the program there, then try again:\n"
                "     cycloctl service stop --container ai_sapiens --name ai_sapiens_sim2real"
            )
        self.say("[ok] the robot program is stopped")

    def build(self):
        code, text = self.shell(
            f"{self.setup} && cd {shlex.quote(str(self.workspace))} && colcon build --symlink-install --packages-select ai_sapiens_sim2real --parallel-workers 1"
            " --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF",
            3600,
        )
        if code:
            raise Failed("the build failed:\n" + "\n".join(text.strip().splitlines()[-15:]))

    def load(self):
        """Start the real program without command output, on a ROS domain of its own, until it has loaded every policy."""
        _, text = self.shell(
            f"{self.setup} && source {shlex.quote(str(self.workspace / 'install/setup.bash'))} && exec ros2 launch ai_sapiens_sim2real ai_sapiens_sim2real.launch.py"
            " command_publisher_enabled:=false wait_for_ready_timeout:=1.0",
            1200,
            until=LOADED,
            ROS_DOMAIN_ID="93",
            ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
            ZENOH_ROUTER_CHECK_ATTEMPTS="-1",
        )
        if LOADED not in text:
            lines = [
                re.sub(r"^\[[^]]*\] (\[(ERROR|FATAL)\] )?(\[[\d.]+\] )?(\[ai_sapiens_sim2real_node\]: )?", "", x)
                for x in text.splitlines()
                if "process has died" not in x
            ]
            first = next((i for i, x in enumerate(text.splitlines()) if re.search(r"\[(ERROR|FATAL)\]|^\S*error:", x, re.I)), -10)
            raise Failed("the robot program does not accept the policies:\n" + "\n".join(lines[first:][:10]))

    def install(self, names):
        command = [sys.executable, str(HERE / "install.py"), str(self.source), *names, *(["--remove"] if self.args.remove else [])]
        p = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        if p.returncode:
            raise Failed(p.stdout.strip())
        return p.stdout[p.stdout.index("motions on the remote control") :].rstrip()

    def run(self):
        names = self.args.names
        self.look()
        if self.args.check:
            self.say("\nReady. Nothing was changed.")
            return
        with tempfile.TemporaryDirectory(prefix="rllab_backup_") as backup:
            before = self.config.read_bytes()
            for name in names:
                if (self.assets / name).is_dir():
                    shutil.copytree(self.assets / name, Path(backup) / name)
            try:
                motions = self.install(names)
                self.say(f"[ok] {'removed' if self.args.remove else 'installed'}: {', '.join(names)}")
                self.say("     building (a minute or more on the robot) ...")
                self.build()
                self.say("[ok] built")
                self.say("     loading every policy with the robot program, command output off ...")
                self.load()
                self.say("[ok] the robot program accepts the configuration and all policies")
            except BaseException as e:
                self.say(f"\nFAILED: {str(e) or type(e).__name__}\n\nPutting the previous state back ...")
                self.config.write_bytes(before)
                for name in names:
                    if (self.assets / name).is_dir():
                        shutil.rmtree(self.assets / name)
                    if (Path(backup) / name).is_dir():
                        shutil.copytree(Path(backup) / name, self.assets / name)
                try:
                    self.build()
                except Failed as again:
                    raise Failed(
                        f"the previous files are back, but building them failed too. Do not start the robot program before this is solved.\n{again}\nDetails: {self.log}"
                    ) from e
                raise Failed(f"the previous configuration and policies are back. Details: {self.log}") from e
        self.say(f"\n{motions}")


def on_robot(args):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def stop(*_):
        raise Failed("the installation was interrupted")

    signal.signal(signal.SIGTERM, stop)
    robot = Robot(args)
    robot.log.write_text("")
    lock = Path(tempfile.gettempdir()) / "rllab_deploy.lock"
    try:
        import fcntl

        with open(lock, "w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise Failed("another deployment is running on this robot") from None
            robot.run()
    except Failed as e:
        robot.say(f"\nSTOPPED: {e}")
        return STOPPED
    return 0


# ---------------------------------------------------------------- here


def passed(name):
    """Every motion must have finished the MuJoCo test of `k1.py export`."""
    problems = []
    for motion in sorted((HERE / "mimic" / name / "params").glob("*.csv")):
        report = HERE / f"test_{motion.stem}.json"
        if not report.is_file():
            problems.append(f"{motion.stem} was not tested in MuJoCo")
        else:
            fell = sum(r["robots"] - r["finished"] for r in json.loads(report.read_text()))
            if fell:
                problems.append(f"{fell} robots fell in the MuJoCo test of {motion.stem}")
    return problems


def pack(names):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        for path in ("deploy.py", "install.py", *(f"{n}_config.yaml" for n in names), *(f"mimic/{n}" for n in names)):
            tar.add(str(HERE / path), path, filter=lambda x: None if Path(x.name).name.startswith(".") else x)
    return data.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help="Policies (default: all in this folder)")
    p.add_argument("--host", help="root@k1-SERIAL.local, or local")
    p.add_argument("--container", default="ai_sapiens")
    p.add_argument("--check", action="store_true", help="Only look, change nothing")
    p.add_argument("--remove", action="store_true", help="Take the policies off the robot")
    p.add_argument("--on-robot", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    available = sorted(x.name for x in (HERE / "mimic").iterdir() if x.is_dir())
    unknown = set(args.names) - set(available)
    if unknown:
        p.error(f"unknown policy {', '.join(sorted(unknown))}; available: {', '.join(available)}")
    args.names = args.names or available
    if args.on_robot:
        return on_robot(args)
    if not args.host or args.host.startswith("-"):
        p.error("--host is needed: root@k1-SERIAL.local, or local for the container of this computer")
    if not args.remove and not args.check:
        problems = [x for n in args.names for x in passed(n)]
        if problems:
            sys.exit(
                "Not sent to the robot:\n  " + "\n  ".join(problems) + "\nRun `python3 k1.py export NAME` again and look at its result."
            )
    options = [*args.names, "--on-robot", *(["--check"] if args.check else []), *(["--remove"] if args.remove else [])]
    inside = (
        'd=$(mktemp -d) && tar xzf - -C "$d" || exit 4; python3 "$d/deploy.py" '
        + " ".join(map(shlex.quote, options))
        + '; code=$?; rm -rf "$d"; exit $code'
    )
    command = ["docker", "exec", "-i", args.container, "bash", "-c", inside]
    if args.host != "local":
        command = ["ssh", "-o", "ServerAliveInterval=15", args.host, " ".join(map(shlex.quote, command))]
    data = pack(args.names)
    print(f"{args.host}: {', '.join(args.names)} ({len(data) / 1e6:.0f} MB)", flush=True)
    try:
        code = subprocess.run(command, input=data).returncode
    except FileNotFoundError as e:
        sys.exit(f"{e.filename} is not installed on this computer")
    except KeyboardInterrupt:
        sys.exit(
            "\nInterrupted here. The robot finishes the step or puts the previous state back; wait a few minutes, then run it with --check."
        )
    if code == 255 and args.host != "local":
        sys.exit(
            f"\nNo connection to {args.host}, or it was lost. Is the robot on and in the same network? If the installation had begun, it goes on there: check with --check."
        )
    if code:
        sys.exit(
            1
            if code == STOPPED
            else f"\nThe container {args.container!r} could not be used (exit code {code}). Is it running? On the robot: docker ps"
        )
    if not args.check:
        print(
            "\nThe robot has not moved. "
            + (
                "The policies are off the robot."
                if args.remove
                else f"Next, with the K1 on the gantry and the emergency stop in hand: \n{GUIDE}, from section 4 on."
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
