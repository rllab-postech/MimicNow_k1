#!/usr/bin/env python3
"""Run exported robot files (scripts/export_robot_policy.py) in MuJoCo, the simulator ROBOTIS tests with, under realistic faults.

    .venv/bin/python scripts/test_robot_policy.py runs/k1_dance/robot/mimic/rllab_dance [--video]

Uses only the exported folder, ROBOTIS's K1 model and a copy of the robot's input code (mimicnow/robot_runtime.py). Different from the
training: another simulator, the motors' speed limits, the torque limits of the robot's safety controller (the ankles' depend on their
angle), commands that arrive late, and a start from standing. Every case has its own robots; a robot has fallen when its pelvis is 25 cm off the reference
height or leans too differently. Runs on the CPU, the robots shared out over processes; every robot draws its own random numbers, so
the number of processes does not change its faults. Passing is a precondition for a test on the gantry, not a proof of safety.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mimicnow.robot_runtime import ACTION_JUMP, ENTRY_TILT, POSITION_LIMIT, RAW_ACTION_LIMIT, PolicyInput, load_network, quat_to_mat  # noqa: E402

# ai_sapiens_safety_controller/config/k1_rev3.yaml: torque limits [Nm]; ankle pitch by joint angle from -47 to 47 deg
LARGE, SMALL = 96.33, 44.27
ANKLE = [59.6, 60.4, 61.2, 62.0, 62.8, 63.7, 64.5, 65.4, 66.2, 67.1, 68.0, 68.9, 69.8, 70.8, 71.7, 72.7, 73.7, 74.7, 75.8, 76.8, 77.9, 79.0, 80.2, 81.3,
         82.5, 83.8, 85.0, 84.9, 84.6, 84.3, 84.0, 83.3, 82.3, 81.3, 80.3, 79.4, 78.5, 77.6, 76.8, 76.0, 75.2, 74.4, 73.7, 72.9, 72.2, 71.4, 70.2, 68.8,
         67.5, 66.2, 64.9, 63.7, 62.4, 61.2, 60.0, 58.8, 57.6, 56.4, 55.3, 54.1, 53.0, 51.8, 50.7, 49.5, 48.0, 46.6, 45.2, 43.8, 42.5, 41.1, 39.8, 38.5,
         37.3, 36.0, 34.8, 33.6, 32.4, 31.2, 30.0, 28.8, 27.7, 26.5, 25.4, 24.3, 23.2, 22.0, 20.9, 19.8, 18.8, 17.7, 16.6, 15.5, 14.4, 13.3]  # fmt: skip
SPEED = {"small": 200 * 2 * np.pi / 60, "large": 110 * 2 * np.pi / 60}  # motor speed limits [rad/s]
SMALL_JOINTS = ("ankle_roll", "shoulder", "elbow", "wrist")

# case: (robots, settings). delay [ms], noise and offsets as in the training, others as relative or absolute half-widths
CASES = {
    "nominal": (2, {}),
    "start from standing": (8, dict(stand=True)),
    "command 10 ms late": (8, dict(delay=10)),
    "command 20 ms late": (8, dict(delay=20)),
    "command 30 ms late": (8, dict(delay=30)),
    "sensor noise": (8, dict(noise=1.0)),
    "slippery floor 0.4": (8, dict(friction=(0.4, 0.4))),
    "motor gains +-20%": (16, dict(gains=0.2)),
    "mass +-10%, centre +-3 cm": (16, dict(mass=0.1, com=0.03)),
    "pushes 0.5 m/s": (16, dict(push=0.5)),
    "everything at once": (
        48,
        dict(stand=True, delay=(4, 16), noise=0.5, friction=(0.4, 1.0), gains=0.1, mass=0.05, com=0.02, offset=0.01, push=0.3),
    ),
}


def find_model():
    if os.environ.get("K1_SCENE"):  # --model, also for the processes
        return os.environ["K1_SCENE"]
    scene = "third_party/ai_sapiens/ai_sapiens_description/mujoco/k1_rev3/scene.xml"
    for place in (ROOT, ROOT.parent / "cyclo_lab"):
        if (place / scene).is_file():
            return str(place / scene)
    raise SystemExit("ROBOTIS's K1 model is missing: run `python k1.py setup`")


def sole_height(m, d):
    """Lowest point of the feet [m]."""
    feet = [g for g in range(m.ngeom) if m.geom_contype[g] and "ankle_roll" in m.body(m.geom_bodyid[g]).name]
    corners = lambda g: m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]] :][: m.mesh_vertnum[m.geom_dataid[g]]]  # noqa: E731
    return min((corners(g) @ d.geom_xmat[g].reshape(3, 3)[2]).min() + d.geom_xpos[g, 2] for g in feet)


class Robots:
    """Simulated robots: each has its own model with its faults and random numbers, and follows the targets it is given."""

    def __init__(self, robots, policy, rngs):
        N, self.policy, self.joints = len(robots), policy, policy.joints
        J = len(self.joints)
        base = mujoco.MjModel.from_xml_path(find_model())
        base.opt.timestep = 0.002
        self.qadr = np.array([base.jnt_qposadr[base.joint(j).id] for j in self.joints])
        self.vadr = np.array([base.jnt_dofadr[base.joint(j).id] for j in self.joints])
        self.act = np.array([base.actuator(f"{j}_motor").id for j in self.joints])
        base.actuator_biastype[self.act] = mujoco.mjtBias.mjBIAS_AFFINE
        base.actuator_ctrllimited[self.act] = 0
        self.imu = base.sensor("imu_quat").adr[0], base.sensor("imu_gyro").adr[0]
        small = np.array([any(k in j for k in SMALL_JOINTS) for j in self.joints])
        self.torque_limit = np.where(small, SMALL, LARGE)
        self.speed_limit = np.where(small, SPEED["small"], SPEED["large"])
        self.ankles, self.ankle_limit = np.array([k for k, j in enumerate(self.joints) if "ankle_pitch" in j]), np.array(ANKLE)
        self.delays, self.noises, self.pushes, self.offsets = np.zeros(N, int), np.zeros(N), np.zeros(N), np.zeros((N, J))
        self.models, self.datas, self.rngs = [], [], rngs
        for i, ((_, number, faults), rng) in enumerate(zip(robots, rngs, strict=True)):
            m = self.faulty_model(base, faults, rng)
            heading = rng.uniform(-np.pi, np.pi) if number else 0.0  # the robot does not know the motion's heading
            self.models.append(m), self.datas.append(self.start(m, heading, faults.get("stand", False)))
            delay = faults.get("delay", 0)
            self.delays[i] = round((rng.uniform(*delay) if isinstance(delay, tuple) else delay) / 2)
            self.noises[i], self.pushes[i] = faults.get("noise", 0), faults.get("push", 0)
            self.offsets[i] = rng.uniform(-faults["offset"], faults["offset"], J) if "offset" in faults else 0
        self.current = np.array([d.qpos[self.qadr] for d in self.datas])  # targets the motors follow
        self.peak_torque, self.peak_speed, self.saturated = np.zeros((N, J)), np.zeros((N, J)), np.zeros((N, J))
        self.hard, self.quick = np.zeros((N, J)), np.zeros((N, J))  # steps above 90% of the torque and of the speed limit

    def faulty_model(self, base, faults, rng):
        m, J = copy.copy(base), len(self.joints)
        gain = 1 + (rng.uniform(-faults["gains"], faults["gains"], (2, J)) if "gains" in faults else 0) * np.ones((2, J))
        m.actuator_biasprm[self.act, 1], m.actuator_biasprm[self.act, 2] = -self.policy.kp * gain[0], -self.policy.kd * gain[1]
        m.geom_friction[:, 0] = rng.uniform(*faults["friction"]) if "friction" in faults else 1.0
        if "mass" in faults:
            scale = 1 + rng.uniform(-faults["mass"], faults["mass"])
            m.body_mass[:] *= scale
            m.body_inertia[:] *= scale
        if "com" in faults:
            m.body_ipos[m.body("torso_link").id] += rng.uniform(-faults["com"], faults["com"], 3)
        return m

    def start(self, m, heading, stand):
        """In the first frame of the motion, moving like it; or standing still on the floor."""
        d, ref = mujoco.MjData(m), self.policy.motion
        turn, first = np.array([np.cos(heading / 2), 0, 0, np.sin(heading / 2)]), np.array([1.0, 0, 0, 0])
        if not stand:
            mujoco.mju_mat2Quat(first, ref.R[0].ravel())
        mujoco.mju_mulQuat(d.qpos[3:7], turn, first)
        d.qpos[:3], d.qpos[self.qadr] = (0, 0, ref.p[0, 2]), self.policy.default if stand else ref.q[0]
        if stand:
            mujoco.mj_forward(m, d)
            d.qpos[2] -= sole_height(m, d)
        else:
            d.qvel[:3] = quat_to_mat(turn[None])[0] @ ref.v[0]
            d.qvel[3:6], d.qvel[self.vadr] = ref.R[0].T @ ref.w[0], ref.qd[0]
        mujoco.mj_forward(m, d)
        return d

    def advance(self, i, target):
        """20 ms of robot ``i``; the target arrives within the tick, whole ticks of delay are the caller's."""
        m, d = self.models[i], self.datas[i]
        for step in range(10):
            if step == self.delays[i] % 10:
                self.current[i] = target
            angle = np.degrees(d.qpos[self.qadr[self.ankles]])
            bound = self.torque_limit.copy()
            bound[self.ankles] = self.ankle_limit[np.clip(np.round(angle + 47).astype(int), 0, len(self.ankle_limit) - 1)]
            # a motor cannot push further in the direction it already turns at its speed limit (fades out over the last 10%)
            speed = d.qvel[self.vadr] / self.speed_limit
            push, pull = bound * np.clip((1 - speed) / 0.1, 0, 1), bound * np.clip((1 + speed) / 0.1, 0, 1)
            m.actuator_forcerange[self.act] = np.stack((-pull, push), 1)
            d.ctrl[self.act] = -m.actuator_biasprm[self.act, 1] * (self.current[i] + self.offsets[i])
            mujoco.mj_step(m, d)
            force, speed = np.abs(d.actuator_force[self.act]), np.abs(d.qvel[self.vadr])
            self.peak_torque[i] = np.maximum(self.peak_torque[i], force)
            self.peak_speed[i] = np.maximum(self.peak_speed[i], speed)
            self.saturated[i] += force > 0.99 * bound
            self.hard[i] += force > 0.9 * bound
            self.quick[i] += speed > 0.9 * self.speed_limit

    def sensors(self):
        """Orientation, angular velocity, joint angles and speeds as the robots measure them, and the true orientation."""
        a, b = self.imu
        quat, gyro = (np.array([d.sensordata[k : k + n] for d in self.datas]) for k, n in ((a, 4), (b, 3)))
        q, qd = self.angles() - self.offsets, np.array([d.qvel[self.vadr] for d in self.datas])
        draw = lambda x: np.array([rng.uniform(-1, 1, x.shape[1]) for rng in self.rngs])  # noqa: E731
        noisy = lambda x, size: x + self.noises[:, None] * size * draw(x)  # noqa: E731
        q, qd, gyro = noisy(q, 0.01), noisy(qd, 0.5), noisy(gyro, 0.2)
        return noisy(quat, 0.01), gyro, q, qd, quat

    def angles(self):
        return np.array([d.qpos[self.qadr] for d in self.datas])

    def push(self):
        for i in np.flatnonzero(self.pushes):
            a = self.rngs[i].uniform(0, 2 * np.pi)
            self.datas[i].qvel[:2] += self.pushes[i] * np.array([np.cos(a), np.sin(a)])


def simulate(folder, motion_file, cases, numbers, seed, watch):
    """Run the robots ``numbers`` of all ``cases`` through the motion, in one process. Returns what happened, one row per robot."""
    policy, network = (
        PolicyInput(folder / "params/sim2real.yaml", motion_file, len(numbers)),
        load_network(folder / "exported/policy.onnx", 1),
    )
    robots = Robots([cases[k] for k in numbers], policy, [np.random.default_rng((seed, k)) for k in numbers])
    ref, N, T = policy.motion, len(numbers), len(policy.motion) - 1
    raw_peak, jump, jump_at = np.zeros(N), np.zeros(N), np.zeros((N, 2), int)
    fell, stopped, joint_error, track = np.full(N, -1), np.full(N, -1), np.full((N, T), np.nan), []
    waiting, previous, shown = [], None, numbers.index(watch) if watch in numbers else None
    for t in range(T):
        if t and t % 1500 == 0 and 0 in numbers:
            print(f"  {t / 50:.0f} of {T / 50:.0f} s", flush=True)
        true_q = robots.angles() - robots.offsets
        *measured, quat = robots.sensors()
        action = network(policy(*measured))
        if t == 0:
            lean = np.arccos(np.clip((quat_to_mat(quat)[:, 2] * ref.R[0][2]).sum(1), -1, 1))
        target = policy.target(action)
        step = np.abs(target - (true_q if previous is None else previous))
        previous = target.copy()
        # what the robot's own software stops at
        fault = (np.abs(target) > POSITION_LIMIT).any(1) | ((np.abs(action) >= RAW_ACTION_LIMIT) & (step >= ACTION_JUMP)).any(1)
        stopped = np.where((stopped < 0) & fault & (fell < 0), t, stopped)
        raw_peak = np.maximum(raw_peak, np.abs(action).max(1) * (fell < 0))
        larger = (step.max(1) > jump) & (fell < 0)
        jump_at[larger] = np.stack((np.full(N, t), step.argmax(1)), 1)[larger]
        jump = np.where(larger, step.max(1), jump)
        waiting.append(target)
        if t % 150 == 75:
            robots.push()
        for i in range(N):
            robots.advance(i, waiting[max(t - robots.delays[i] // 10, 0)][i])
        z, R = np.array([d.qpos[2] for d in robots.datas]), quat_to_mat(np.array([d.qpos[3:7] for d in robots.datas]))
        q = robots.angles()
        down = (np.abs(z - ref.p[t + 1, 2]) > 0.25) | (np.abs(R[:, 2, 2] - ref.R[t + 1][2, 2]) > 0.8)
        fell = np.where((fell < 0) & down, t + 1, fell)
        if t >= (50 if len(ref) > 100 else 0):  # after the start
            joint_error[:, t] = np.degrees(np.abs(q - ref.q[t + 1]).mean(1))
        if shown is not None:
            track.append(np.r_[robots.datas[shown].qpos[:3], R[shown].ravel(), q[shown]])
    rows = dict(number=np.array(numbers), fell=fell, stopped=stopped, joint_error=joint_error, lean=lean)
    rows |= dict(raw_peak=raw_peak, jump=jump, jump_at=jump_at)
    rows |= {k: getattr(robots, k) for k in ("peak_torque", "peak_speed", "saturated", "hard", "quick")}
    return rows, None if shown is None else (np.stack(track), policy.align[shown])


def test(folder, motion_file, args, pool):
    title = motion_file.stem
    cases = [(case, k, faults) for case, (n, faults) in CASES.items() for k in range(max(round(n * args.robots), 1))]
    N, names, watch = len(cases), np.array([c[0] for c in cases]), min(args.watch, len(cases) - 1)
    # every process gets robots of all kinds
    parts = [list(range(k, N, args.processes)) for k in range(min(args.processes, N))]
    done = [pool.submit(simulate, folder, motion_file, cases, part, args.seed, watch) for part in parts]
    done = [d.result() for d in done]
    order = np.argsort(np.concatenate([rows["number"] for rows, _ in done]))
    robots = SimpleNamespace(**{k: np.concatenate([rows[k] for rows, _ in done])[order] for k in done[0][0]})
    policy = PolicyInput(folder / "params/sim2real.yaml", motion_file)
    small = np.array([any(k in j for k in SMALL_JOINTS) for j in policy.joints])
    robots.joints, robots.torque_limit = policy.joints, np.where(small, SMALL, LARGE)
    robots.speed_limit = np.where(small, SPEED["small"], SPEED["large"])
    T, fell = len(policy.motion) - 1, robots.fell
    print(f"\n{title}: {len(policy.motion) / 50:.1f} s")
    if (robots.lean > ENTRY_TILT).any():  # the runtime refuses to start leaning differently from the first frame
        print(f"  the first frame leans {np.degrees(robots.lean.max()):.0f} deg from standing: the robot will refuse to start")
    result = summarize(names, fell, robots.stopped, robots.joint_error)
    calm = np.isin(names, ("nominal", "sensor noise", "start from standing")) & (fell < 0)
    if calm.any():
        print_load(robots, calm, T)
        w = np.flatnonzero(calm)[robots.jump[calm].argmax()]
        print(
            f"             network output up to {robots.raw_peak[calm].max():.1f} (the robot stops at {RAW_ACTION_LIMIT:.0f} with a jump of "
            f"90 deg; largest jump {np.degrees(robots.jump[w]):.0f} deg: {robots.joints[robots.jump_at[w, 1]]} at "
            f"{robots.jump_at[w, 0] / 50:.2f} s, {names[w]})"
        )
        print_cautions(robots, calm, T)
    out = folder.parents[1]
    (out / f"test_{title}.json").write_text(json.dumps(result, indent=1) + "\n")
    if args.video:
        track, back = next(shown for _, shown in done if shown is not None)
        film(title, policy.motion, track, back, int(fell[watch]), names[watch], out / f"test_{title}.mp4", args)
    return result


def summarize(names, fell, stopped, joint_error):
    """One line and one entry per case."""
    print(f"{'case':28s} {'finished':>9s} {'first fall':>11s} {'joint error':>12s} {'safety stops':>13s}")
    result = []
    for case in CASES:
        i = np.flatnonzero(names == case)
        good, falls, stops = i[fell[i] < 0], fell[i][fell[i] >= 0], int((stopped[i] >= 0).sum())
        error = float(np.nanmean(joint_error[good])) if len(good) else None
        first = float(falls.min() / 50) if len(falls) else None
        result.append(dict(case=case, robots=len(i), finished=len(good), first_fall_s=first, joint_error_deg=error, safety_stops=stops))
        fall = "-" if first is None else f"{first:.1f} s"
        print(f"{case:28s} {len(good):4d}/{len(i):<4d} {fall:>11s} {np.nan if error is None else error:9.1f} deg {stops:13d}")
    return result


def print_load(robots, calm, T):
    use = robots.peak_torque[calm].max(0) / robots.torque_limit
    fast = robots.peak_speed[calm].max(0) / robots.speed_limit
    busy = robots.saturated[calm].mean(0) / (T * 10)
    a, b, c = use.argmax(), fast.argmax(), busy.argmax()
    print(
        f"undisturbed: torque up to {use[a]:.0%} of the limit ({robots.joints[a]}), at the limit for {busy[c]:.1%} of the time "
        f"({robots.joints[c]}); speed up to {fast[b]:.0%} ({robots.joints[b]})"
    )


def print_cautions(robots, calm, T):
    advice = "the motor may not follow, slow the motion down", "watch the motor's temperature"
    for what, count, todo in zip(("SPEED", "torque"), (robots.quick, robots.hard), advice, strict=True):
        seconds = count[calm].max(0) * 0.002
        if seconds.max() > 0:
            k = seconds.argmax()
            print(
                f"             CAUTION, {what}: {robots.joints[k]} is above 90% of its limit for {seconds[k]:.2f} s of {T / 50:.0f} s "
                f"(worst robot); {todo}"
            )


def film(title, ref, simulated, back, fell, case, path, args):
    os.environ["MIMICNOW_ROBOT"] = "k1"
    sys.path.insert(0, str(ROOT / "scripts"))
    from record_video import render

    # shown with the heading of the motion
    reference = np.concatenate((ref.p, ref.R.reshape(-1, 9), ref.q), 1)[1:]
    simulated[:, :3] = simulated[:, :3] @ back.T
    simulated[:, 3:12] = (back @ simulated[:, 3:12].reshape(-1, 3, 3)).reshape(-1, 9)
    render(title, reference, simulated, None if fell < 0 else fell, f"MuJoCo, {case}", find_model(), path, jobs=args.jobs)
    print(f"video: {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", help="Exported policies (with exported/ and params/); all their motions are tested")
    p.add_argument("--processes", type=int, default=max((os.cpu_count() or 2) // 2, 1), help="Processes that simulate the robots")
    p.add_argument("--robots", type=float, default=1.0, help="Share of the robots per case (0.25 for motions of minutes)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video", action="store_true")
    p.add_argument("--jobs", type=int, default=4, help="Processes that render the video")
    p.add_argument("--watch", type=int, default=1, help="Robot in the video")
    p.add_argument("--model", help="scene.xml of a changed K1 with the same joints, for example with a guard (default: ROBOTIS's K1)")
    args = p.parse_args()
    if args.model:
        os.environ["K1_SCENE"] = str(Path(args.model).resolve())
    motions = [(Path(f), m) for f in args.folders for m in sorted((Path(f) / "params").glob("*.csv"))]
    os.environ.update({f"{k}_NUM_THREADS": "1" for k in ("OMP", "OPENBLAS", "MKL")})  # one core per process
    with ProcessPoolExecutor(args.processes, multiprocessing.get_context("spawn")) as pool:
        results = [r for folder, motion in motions for r in test(folder, motion, args, pool)]
    lost = [r for r in results if r["finished"] < r["robots"]]
    print(
        "\nAll robots finished."
        if not lost
        else f"\nNot ready for the robot: {sum(r['robots'] - r['finished'] for r in lost)} robots fell."
    )
    raise SystemExit(0 if not lost else 2)


if __name__ == "__main__":
    main()
