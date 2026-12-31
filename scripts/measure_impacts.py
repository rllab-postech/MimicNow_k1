#!/usr/bin/env python3
"""How hard which part of the K1 hits the floor in MuJoCo: while a robot policy runs, or when the robot just falls.

    .venv/bin/python scripts/measure_impacts.py runs/k1_roll/robot/mimic/rllab_roll                        # a policy, link by link
    .venv/bin/python scripts/measure_impacts.py POLICY --model lite/scene.xml full/scene.xml               # with one guard and with another
    .venv/bin/python scripts/measure_impacts.py --falls 400 --model lite/scene.xml                         # 400 falls in any orientation

Parts added to the K1 (collision shapes named guard_*) are listed apart from the link they sit on: "torso_link, guard".
Forces are those of MuJoCo's stiff floor: good for comparing motions, policies and guards with each other, not for the strength of a part.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_robot_policy  # noqa: E402

CASES = {
    "nominal": {},
    "start from standing": dict(stand=True),
    "mass +-10%": dict(mass=0.1),
    "motor gains +-20%": dict(gains=0.2),
    "slippery floor 0.4": dict(friction=(0.4, 0.4)),
    "command 20 ms late": dict(delay=20),
}
HARD = 3.0  # body weights: a hard hit of a fall


class FloorForces:
    """Largest floor force per part [N] with its time, and the whole floor force over time."""

    def __init__(self):
        self.peaks, self.total, self.force = {}, [], np.zeros(6)

    def add(self, m, d):
        now = {}
        for c in range(d.ncon):
            geoms = d.contact[c].geom
            bodies = m.geom_bodyid[geoms]
            if bodies.min() == 0 < bodies.max():
                mujoco.mj_contactForce(m, d, c, self.force)
                name = m.body(bodies.max()).name + (", guard" if m.geom(geoms[bodies.argmax()]).name.startswith("guard_") else "")
                now[name] = now.get(name, 0.0) + self.force[0]
        self.total.append(sum(now.values()))
        for name, value in now.items():
            self.peaks[name] = max(self.peaks.get(name, (0.0, 0.0)), (value, len(self.total) * m.opt.timestep))


def one_robot(scene, folder, motion, case, seed):
    """Peak floor forces of a robot that runs the policy, peak of the whole floor force over 10 ms, largest tilt [deg], whether it fell."""
    os.environ["K1_SCENE"] = scene
    step, forces, upright = mujoco.mj_step, FloorForces(), [1.0]

    def watched_step(m, d):
        step(m, d)
        forces.add(m, d)
        upright[0] = min(upright[0], 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2))

    mujoco.mj_step = watched_step
    try:
        rows, _ = test_robot_policy.simulate(folder, motion, [(case, seed, CASES[case])], [0], seed, None)
    finally:
        mujoco.mj_step = step
    whole = np.convolve(forces.total, np.ones(5) / 5, "same").max()
    return case, forces.peaks, whole, np.degrees(np.arccos(max(upright[0], -1.0))), rows["fell"][0] >= 0


def one_fall(scene, seed):
    """Peak floor forces of a robot that comes down from 2 to 25 cm in any orientation, moving and turning, its motors holding a random pose."""
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_path(scene)
    d = mujoco.MjData(m)
    m.opt.timestep = 0.002
    joints = [m.joint(j).name.removesuffix("_joint") for j in range(1, m.njnt)]
    small = np.array([any(k in j for k in test_robot_policy.SMALL_JOINTS) for j in joints])
    kp, kd = np.where(small, 22.3, 76.45), np.where(small, 1.42, 4.87)  # as in training: 10 Hz, damping ratio 2
    limit = np.where(small, test_robot_policy.SMALL, test_robot_policy.LARGE)
    pose = {"waist_yaw": rng.uniform(-0.35, 0.35)}
    swing = rng.uniform(-2.6, 0.6)
    for side, sign in (("left", 1), ("right", -1)):
        crouch = rng.uniform()
        pose |= {f"{side}_hip_pitch": -0.2 - 1.7 * crouch, f"{side}_knee": 0.3 + 1.7 * crouch, f"{side}_ankle_pitch": -0.2}
        pose |= {
            f"{side}_shoulder_pitch": swing,
            f"{side}_shoulder_roll": sign * rng.uniform(0.15, 0.7),
            f"{side}_elbow": rng.uniform(0.1, 1.4),
        }
    q = np.clip([pose.get(j, 0.0) + 0.08 * rng.normal() for j in joints], *m.jnt_range[1:].T)
    quat = rng.normal(size=4)
    d.qpos[3:7], d.qpos[7:] = quat / np.linalg.norm(quat), q
    mujoco.mj_forward(m, d)
    floor = int(np.flatnonzero(m.geom_bodyid == 0)[0])
    shapes = np.flatnonzero((m.geom_contype > 0) & (m.geom_bodyid > 0))
    d.qpos[2] += rng.uniform(0.02, 0.25) - min(mujoco.mj_geomDistance(m, d, int(g), floor, 3.0, None) for g in shapes)
    d.qvel[:2], d.qvel[3:6] = 0.8 * rng.normal(size=2), d.xmat[1].reshape(3, 3).T @ (rng.normal(size=3) * [2, 3, 1])
    forces = FloorForces()
    for _ in range(900):
        d.ctrl[:] = np.clip(kp * (q - d.qpos[7:]) - kd * d.qvel[6:], -limit, limit)
        mujoco.mj_step(m, d)
        forces.add(m, d)
    return forces.peaks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, nargs="?", help="Exported policy: .../robot/mimic/rllab_NAME")
    p.add_argument("--robots", type=int, default=3, help="Robots per case")
    p.add_argument("--falls", type=int, default=0, help="Instead of a policy: this many falls in random orientations")
    p.add_argument("--processes", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    p.add_argument(
        "--model", nargs="+", help="scene.xml of changed K1s with the same joints, for example with a guard (default: ROBOTIS's K1)"
    )
    args = p.parse_args()
    if bool(args.folder) == bool(args.falls):
        p.error("give the folder of an exported policy or --falls")
    os.environ.update({f"{k}_NUM_THREADS": "1" for k in ("OMP", "OPENBLAS", "MKL")})
    scenes = [str(Path(x).resolve()) for x in args.model or [test_robot_policy.find_model()]]
    with ProcessPoolExecutor(args.processes, multiprocessing.get_context("spawn")) as pool:
        motions = sorted((args.folder / "params").glob("*.csv")) if args.folder else []
        started = []
        for scene in scenes:  # all at once: the processes stay busy until the last model
            title = Path(scene).parent.name if args.model else "K1"
            for x in motions:
                robots = [pool.submit(one_robot, scene, args.folder, x, case, seed) for case in CASES for seed in range(args.robots)]
                started.append((report, f"{title}, {x.stem}", scene, robots))
            if args.falls:
                started.append((report_falls, title, scene, [pool.submit(one_fall, scene, seed) for seed in range(args.falls)]))
        for show, title, scene, jobs in started:
            show(title, [job.result() for job in jobs], mujoco.MjModel.from_xml_path(scene).body_mass.sum() * 9.81)


def report(title, robots, weight):
    print(f"\n{title}: floor forces in body weights ({weight:.0f} N); {sum(r[-1] for r in robots)} of {len(robots)} robots fell")
    print(f"{'case':22s} {'whole body':>10s} {'largest tilt':>13s}")
    for case in CASES:
        mine = [r for r in robots if r[0] == case]
        print(f"{case:22s} {max(r[2] for r in mine) / weight:10.1f} {max(r[3] for r in mine):9.0f} deg")
    print(f"{'part':36s} {'robots':>7s} {'median':>7s} {'worst':>6s}  at")
    for name, hits in parts([r[1] for r in robots]):
        if max(hits)[0] < 0.05 * weight:
            continue  # a graze
        median = np.median([force for force, _ in hits]) / weight
        print(f"{name:36s} {len(hits):3d}/{len(robots):<3d} {median:7.1f} {max(hits)[0] / weight:6.1f}  {max(hits)[1]:.2f} s")


def report_falls(title, falls, weight):
    print(
        f"\n{title}: {len(falls)} falls in random orientations; share in which a part hits the floor with more than {HARD:g} body weights"
    )
    print(f"{'part':36s} {'share':>6s} {'worst':>6s}")
    for name, hits in parts(falls):
        hard = sum(force > HARD * weight for force, _ in hits)
        if hard:
            print(f"{name:36s} {hard / len(falls):6.0%} {max(hits)[0] / weight:6.1f}")


def parts(robots):
    """(part, its peaks in the robots in which it touched the floor), hardest hit first."""
    hits = {name: [peaks[name] for peaks in robots if name in peaks] for name in set().union(*robots)}
    return sorted(hits.items(), key=lambda item: -max(item[1])[0])


if __name__ == "__main__":
    main()
