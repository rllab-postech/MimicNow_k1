#!/usr/bin/env python3
"""How hard a robot policy hits the floor, link by link, in the MuJoCo test of scripts/test_robot_policy.py: for rolls and falls.

    .venv/bin/python scripts/measure_impacts.py runs/k1_roll/robot/mimic/rllab_roll [--model scene.xml]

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


def one_robot(folder, motion, case, seed):
    """Peak floor force per link [N] and its time, peak of the whole floor force over 10 ms, largest tilt [deg], whether it fell."""
    step, peaks, total, upright, force = mujoco.mj_step, {}, [], [1.0], np.zeros(6)

    def watched_step(m, d):
        step(m, d)
        now = {}
        for c in range(d.ncon):
            bodies = m.geom_bodyid[d.contact[c].geom]
            if bodies.min() == 0 < bodies.max():
                mujoco.mj_contactForce(m, d, c, force)
                name = m.body(bodies.max()).name
                now[name] = now.get(name, 0.0) + force[0]
        total.append(sum(now.values()))
        for name, value in now.items():
            peaks[name] = max(peaks.get(name, (0.0, 0.0)), (value, len(total) * m.opt.timestep))
        upright[0] = min(upright[0], 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2))

    mujoco.mj_step = watched_step
    try:
        rows, _ = test_robot_policy.simulate(folder, motion, [(case, seed, CASES[case])], [0], seed, None)
    finally:
        mujoco.mj_step = step
    whole = np.convolve(total, np.ones(5) / 5, "same").max()
    return case, peaks, whole, np.degrees(np.arccos(max(upright[0], -1.0))), rows["fell"][0] >= 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, help="Exported policy: .../robot/mimic/rllab_NAME")
    p.add_argument("--robots", type=int, default=3, help="Robots per case")
    p.add_argument("--processes", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    p.add_argument("--model", help="scene.xml of a changed K1 with the same joints, for example with a guard (default: ROBOTIS's K1)")
    args = p.parse_args()
    if args.model:
        os.environ["K1_SCENE"] = str(Path(args.model).resolve())
    os.environ.update({f"{k}_NUM_THREADS": "1" for k in ("OMP", "OPENBLAS", "MKL")})
    weight = mujoco.MjModel.from_xml_path(test_robot_policy.find_model()).body_mass.sum() * 9.81
    with ProcessPoolExecutor(args.processes, multiprocessing.get_context("spawn")) as pool:
        for motion in sorted((args.folder / "params").glob("*.csv")):
            jobs = [pool.submit(one_robot, args.folder, motion, case, seed) for case in CASES for seed in range(args.robots)]
            report(motion.stem, [job.result() for job in jobs], weight)


def report(title, robots, weight):
    print(f"\n{title}: floor forces in body weights ({weight:.0f} N); {sum(r[-1] for r in robots)} of {len(robots)} robots fell")
    print(f"{'case':22s} {'whole body':>10s} {'largest tilt':>13s}")
    for case in CASES:
        mine = [r for r in robots if r[0] == case]
        print(f"{case:22s} {max(r[2] for r in mine) / weight:10.1f} {max(r[3] for r in mine):9.0f} deg")
    print(f"{'link':30s} {'robots':>7s} {'median':>7s} {'worst':>6s}  at")
    links = {name: [r[1][name] for r in robots if name in r[1]] for name in set().union(*(r[1] for r in robots))}
    for name, hits in sorted(links.items(), key=lambda item: -max(item[1])[0]):
        if max(hits)[0] < 0.05 * weight:
            continue  # a graze
        median = np.median([force for force, _ in hits]) / weight
        print(f"{name:30s} {len(hits):3d}/{len(robots):<3d} {median:7.1f} {max(hits)[0] / weight:6.1f}  {max(hits)[1]:.2f} s")


if __name__ == "__main__":
    main()
