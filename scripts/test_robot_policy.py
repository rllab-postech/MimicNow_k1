#!/usr/bin/env python3
"""Run exported robot files (scripts/export_robot_policy.py) in MuJoCo, the simulator ROBOTIS tests with, under realistic faults.

    .venv/bin/python scripts/test_robot_policy.py runs/k1_dance/robot/mimic/rllab_dance [--video]

Uses only the exported folder, ROBOTIS's K1 model and a copy of the robot's input code (mimicnow/robot_runtime.py). Different from the
training: another simulator, the motors' speed limits, the torque limits of the robot's safety controller (the ankles' depend on their
angle), commands that arrive late, and a start from standing. Every case has its own robots; a robot has fallen when its pelvis is 25 cm off the reference
height or leans too differently. Runs on the CPU. Passing is a precondition for a test on the gantry, not a proof of safety.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import sys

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
    "everything at once": (48, dict(stand=True, delay=(4, 16), noise=0.5, friction=(0.4, 1.0), gains=0.1, mass=0.05, com=0.02, offset=0.01, push=0.3)),
}


def find_model():
    scene = "third_party/ai_sapiens/ai_sapiens_description/mujoco/k1_rev3/scene.xml"
    for place in (ROOT, ROOT.parent / "cyclo_lab"):
        if (place / scene).is_file():
            return str(place / scene)
    raise SystemExit("ROBOTIS's K1 model is missing: run `python k1.py setup`")


def test(folder, motion_file, args):
    import mujoco

    title = motion_file.stem
    robots = [(case, k, dict(s)) for case, (n, s) in CASES.items() for k in range(max(round(n * args.robots), 1))]
    N, rng = len(robots), np.random.default_rng(args.seed)
    policy = PolicyInput(folder / "params/sim2real.yaml", motion_file, N)
    network, ref, joints = load_network(folder / "exported/policy.onnx"), policy.motion, policy.joints
    J = len(joints)
    base = mujoco.MjModel.from_xml_path(find_model())
    base.opt.timestep = 0.002
    qadr = np.array([base.jnt_qposadr[base.joint(j).id] for j in joints])
    vadr = np.array([base.jnt_dofadr[base.joint(j).id] for j in joints])
    act = np.array([base.actuator(f"{j}_motor").id for j in joints])
    small = np.array([any(k in j for k in SMALL_JOINTS) for j in joints])
    limit, speed_limit = np.where(small, SMALL, LARGE), np.where(small, SPEED["small"], SPEED["large"])
    ankles, table = np.array([k for k, j in enumerate(joints) if "ankle_pitch" in j]), np.array(ANKLE)
    base.actuator_biastype[act] = mujoco.mjtBias.mjBIAS_AFFINE
    base.actuator_ctrllimited[act] = 0
    imu_quat, imu_gyro = base.sensor("imu_quat").adr[0], base.sensor("imu_gyro").adr[0]
    draw = lambda half: rng.uniform(-half, half)  # noqa: E731

    models, datas, delays, noises, offsets, pushes = [], [], np.zeros(N, int), np.zeros(N), np.zeros((N, J)), np.zeros(N)
    for i, (_, k, s) in enumerate(robots):
        m = copy.copy(base)
        gain = 1 + (rng.uniform(-s["gains"], s["gains"], (2, J)) if "gains" in s else 0) * np.ones((2, J))
        m.actuator_biasprm[act, 1], m.actuator_biasprm[act, 2] = -policy.kp * gain[0], -policy.kd * gain[1]
        friction = rng.uniform(*s["friction"]) if "friction" in s else 1.0
        m.geom_friction[:, 0] = friction
        if "mass" in s:
            scale = 1 + draw(s["mass"])
            m.body_mass[:] *= scale
            m.body_inertia[:] *= scale
        if "com" in s:
            m.body_ipos[m.body("torso_link").id] += rng.uniform(-s["com"], s["com"], 3)
        d = mujoco.MjData(m)
        q0 = policy.default if s.get("stand") else ref.q[0]
        d.qpos[qadr] = q0
        heading = rng.uniform(-np.pi, np.pi) if k else 0.0  # the robot does not know the motion's heading
        turn = np.array([np.cos(heading / 2), 0, 0, np.sin(heading / 2)])
        start = np.zeros(4)
        if s.get("stand"):
            start[:] = 1, 0, 0, 0
        else:
            mujoco.mju_mat2Quat(start, ref.R[0].ravel())
        mujoco.mju_mulQuat(d.qpos[3:7], turn, start)
        d.qpos[:3] = 0, 0, ref.p[0, 2]
        if s.get("stand"):  # stand on the floor
            mujoco.mj_forward(m, d)
            feet = [g for g in range(m.ngeom) if m.geom_contype[g] and "ankle_roll" in m.body(m.geom_bodyid[g]).name]
            low = min(
                (m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]] :][: m.mesh_vertnum[m.geom_dataid[g]]] @ d.geom_xmat[g].reshape(3, 3)[2]).min()
                + d.geom_xpos[g, 2]
                for g in feet
            )
            d.qpos[2] -= low
        else:
            R0 = quat_to_mat(turn[None])[0]
            d.qvel[:3], d.qvel[3:6], d.qvel[vadr] = R0 @ ref.v[0], ref.R[0].T @ ref.w[0], ref.qd[0]
        mujoco.mj_forward(m, d)
        delay = s.get("delay", 0)
        delays[i] = round((rng.uniform(*delay) if isinstance(delay, tuple) else delay) / 2)
        noises[i], pushes[i] = s.get("noise", 0), s.get("push", 0)
        offsets[i] = rng.uniform(-s["offset"], s["offset"], J) if "offset" in s else 0
        models.append(m), datas.append(d)

    current = np.array([d.qpos[qadr] for d in datas])  # targets the motors follow
    peak_torque, peak_speed, saturated = np.zeros((N, J)), np.zeros((N, J)), np.zeros((N, J))
    hard, quick = np.zeros((N, J)), np.zeros((N, J))  # steps above 90% of the torque and of the speed limit
    raw_peak, jump, jump_at = np.zeros(N), np.zeros(N), np.zeros((N, 2), int)
    fell, stopped = np.full(N, -1), np.full(N, -1)
    T = len(ref) - 1
    joint_error, height_error, track = np.zeros((N, T)), np.zeros((N, T)), []

    def advance(i, target):
        m, d = models[i], datas[i]
        for step in range(10):
            if step == delays[i] % 10:
                current[i] = target
            angle = np.degrees(d.qpos[qadr[ankles]])
            bound = limit.copy()
            bound[ankles] = table[np.clip(np.round(angle + 47).astype(int), 0, len(table) - 1)]
            # a motor cannot push further in the direction it already turns at its speed limit (fades out over the last 10%)
            speed = d.qvel[vadr] / speed_limit
            push, pull = bound * np.clip((1 - speed) / 0.1, 0, 1), bound * np.clip((1 + speed) / 0.1, 0, 1)
            m.actuator_forcerange[act] = np.stack((-pull, push), 1)
            d.ctrl[act] = -m.actuator_biasprm[act, 1] * (current[i] + offsets[i])
            mujoco.mj_step(m, d)
            force = np.abs(d.actuator_force[act])
            peak_torque[i] = np.maximum(peak_torque[i], force)
            saturated[i] += force > 0.99 * bound
            hard[i] += force > 0.9 * bound
            quick[i] += np.abs(d.qvel[vadr]) > 0.9 * speed_limit
            peak_speed[i] = np.maximum(peak_speed[i], np.abs(d.qvel[vadr]))

    waiting, previous = [[] for _ in range(N)], None
    with ThreadPoolExecutor(args.threads) as pool:
        for t in range(T):
            if t and t % 1500 == 0:
                print(f"  {t / 50:.0f} of {T / 50:.0f} s, {(fell < 0).sum()} of {N} robots standing", flush=True)
            quat = np.array([d.sensordata[imu_quat : imu_quat + 4] for d in datas])
            gyro = np.array([d.sensordata[imu_gyro : imu_gyro + 3] for d in datas])
            q, qd = np.array([d.qpos[qadr] for d in datas]) - offsets, np.array([d.qvel[vadr] for d in datas])
            n = noises[:, None]
            q_, qd_, gyro_ = (
                q + n * 0.01 * rng.uniform(-1, 1, q.shape),
                qd + n * 0.5 * rng.uniform(-1, 1, q.shape),
                gyro + n * 0.2 * rng.uniform(-1, 1, gyro.shape),
            )
            quat_ = quat + n * 0.01 * rng.uniform(-1, 1, quat.shape)
            action = network(policy(quat_, gyro_, q_, qd_))
            if t == 0:  # the runtime refuses to start leaning differently from the first frame
                lean = np.arccos(np.clip((quat_to_mat(quat)[:, 2] * ref.R[0][2]).sum(1), -1, 1))
                if (lean > ENTRY_TILT).any():
                    print(f"  the first frame leans {np.degrees(lean.max()):.0f} deg from standing: the robot will refuse to start")
            target = policy.target(action)
            step_size = np.abs(target - (q if previous is None else previous))
            fault = (np.abs(target) > POSITION_LIMIT).any(1) | ((np.abs(action) >= RAW_ACTION_LIMIT) & (step_size >= ACTION_JUMP)).any(1)
            stopped = np.where((stopped < 0) & fault & (fell < 0), t, stopped)
            raw_peak = np.maximum(raw_peak, np.abs(action).max(1) * (fell < 0))
            larger = (step_size.max(1) > jump) & (fell < 0)
            jump_at[larger] = np.stack((np.full(N, t), step_size.argmax(1)), 1)[larger]
            jump = np.where(larger, step_size.max(1), jump)
            previous = target.copy()
            for i in range(N):  # whole ticks of delay; the rest within the tick
                waiting[i].append(target[i])
            apply = np.array([waiting[i][max(len(waiting[i]) - 1 - delays[i] // 10, 0)] for i in range(N)])
            if t % 150 == 75:
                for i in np.flatnonzero(pushes):
                    a = rng.uniform(0, 2 * np.pi)
                    datas[i].qvel[:2] += pushes[i] * np.array([np.cos(a), np.sin(a)])
            list(pool.map(advance, range(N), apply))
            z, R = np.array([d.qpos[2] for d in datas]), quat_to_mat(np.array([d.qpos[3:7] for d in datas]))
            settled = t >= (50 if len(ref) > 100 else 0)
            down = (np.abs(z - ref.p[t + 1, 2]) > 0.25) | (np.abs(R[:, 2, 2] - ref.R[t + 1][2, 2]) > 0.8)
            fell = np.where((fell < 0) & down, t + 1, fell)
            joint_error[:, t] = np.degrees(np.abs(np.array([d.qpos[qadr] for d in datas]) - ref.q[t + 1]).mean(1)) if settled else np.nan
            height_error[:, t] = z - ref.p[t + 1, 2]
            track.append(np.r_[datas[args.watch].qpos[:3], R[args.watch].ravel(), datas[args.watch].qpos[qadr]])
    names, result = [r[0] for r in robots], []
    print(f"\n{title}: {len(ref) / 50:.1f} s")
    print(f"{'case':28s} {'finished':>9s} {'first fall':>11s} {'joint error':>12s} {'safety stops':>13s}")
    for case in CASES:
        i = np.array([k for k, n in enumerate(names) if n == case])
        ok = fell[i] < 0
        good = i[ok]
        error = float(np.nanmean(joint_error[good])) if ok.any() else float("nan")
        falls = fell[i][~ok]
        result.append(
            dict(
                case=case,
                robots=len(i),
                finished=int(ok.sum()),
                first_fall_s=float(falls.min() / 50) if len(falls) else None,
                joint_error_deg=None if np.isnan(error) else error,
                safety_stops=int((stopped[i] >= 0).sum()),
            )
        )
        print(
            f"{case:28s} {ok.sum():4d}/{len(i):<4d} {(f'{falls.min() / 50:.1f} s' if len(falls) else '-'):>11s} {error:9.1f} deg {(stopped[i] >= 0).sum():13d}"
        )
    alive = fell < 0
    calm = np.array([n in ("nominal", "sensor noise", "start from standing") for n in names]) & alive
    if calm.any():
        use = peak_torque[calm].max(0) / limit
        fast = peak_speed[calm].max(0) / speed_limit
        busy = saturated[calm].mean(0) / (T * 10)
        a, b, c = use.argmax(), fast.argmax(), busy.argmax()
        print(
            f"undisturbed: torque up to {use[a]:.0%} of the limit ({joints[a]}), at the limit for {busy[c]:.1%} of the time ({joints[c]}); speed up to {fast[b]:.0%} ({joints[b]})"
        )
        w = np.flatnonzero(calm)[jump[calm].argmax()]
        print(
            f"             network output up to {raw_peak[calm].max():.1f} (the robot stops at {RAW_ACTION_LIMIT:.0f} with a jump of 90 deg; largest jump {np.degrees(jump[w]):.0f} deg: {joints[jump_at[w, 1]]} at {jump_at[w, 0] / 50:.2f} s, {names[w]})"
        )
        for what, count in (("SPEED", quick), ("torque", hard)):
            seconds = count[calm].max(0) * 0.002
            if seconds.max() > 0:
                k = seconds.argmax()
                print(
                    f"             CAUTION, {what}: {joints[k]} is above 90% of its limit for {seconds[k]:.2f} s of {T / 50:.0f} s (worst robot)"
                    + ("; the motor may not follow, slow the motion down" if what == "SPEED" else "; watch the motor's temperature")
                )
    (folder.parents[1] / f"test_{title}.json").write_text(json.dumps(result, indent=1) + "\n")
    if args.video:
        os.environ["MIMICNOW_ROBOT"] = "k1"
        sys.path.insert(0, str(ROOT / "scripts"))
        from record_video import render

        reference = np.concatenate((ref.p, ref.R.reshape(-1, 9), ref.q), 1)[1:]
        watched, simulated = int(fell[args.watch]), np.stack(track)
        back = policy.align[args.watch]  # shown with the heading of the motion
        simulated[:, :3], simulated[:, 3:12] = simulated[:, :3] @ back.T, (back @ simulated[:, 3:12].reshape(-1, 3, 3)).reshape(-1, 9)
        render(
            title,
            reference,
            simulated,
            None if watched < 0 else watched,
            f"MuJoCo, {names[args.watch]}",
            find_model(),
            folder.parents[1] / f"test_{title}.mp4",
            jobs=args.jobs,
        )
        print(f"video: {folder.parents[1] / f'test_{title}.mp4'}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", help="Exported policies (with exported/ and params/); all their motions are tested")
    p.add_argument("--threads", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    p.add_argument("--robots", type=float, default=1.0, help="Share of the robots per case (0.25 for motions of minutes)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video", action="store_true")
    p.add_argument("--jobs", type=int, default=4, help="Processes that render the video")
    p.add_argument("--watch", type=int, default=1, help="Robot in the video")
    args = p.parse_args()
    motions = [(Path(f), m) for f in args.folders for m in sorted((Path(f) / "params").glob("*.csv"))]
    results = [r for folder, motion in motions for r in test(folder, motion, args)]
    lost = [r for r in results if r["finished"] < r["robots"]]
    print("\nAll robots finished." if not lost else f"\nNot ready for the robot: {sum(r['robots'] - r['finished'] for r in lost)} robots fell.")
    raise SystemExit(0 if not lost else 2)


if __name__ == "__main__":
    main()
