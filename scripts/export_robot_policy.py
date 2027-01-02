#!/usr/bin/env python3
"""Export a K1 policy for ROBOTIS's robot software (ai_sapiens_sim2real), in the layout of its policy assets.

    .venv/bin/python scripts/export_robot_policy.py --checkpoint runs/k1_dance/final.pt --motion-dir data/k1_motions/store --name dance --out-dir runs/k1_dance/robot

Writes one policy asset with all motions of the store: <out-dir>/mimic/rllab_<name>/ with exported/policy.onnx, params/sim2real.yaml and
params/<motion>.csv; the entries for the robot's k1_config.yaml; install.py, which puts both into a checkout of ai_sapiens; and deploy.py, which does
that on the robot.
The runtime's BlinkMimic input has the same content as
MimicNow's, so its software needs no change. Policies with root_feedback cannot be exported: the runtime has no position.
The network is checked against the original on random and on real inputs. Runs on the CPU.
"""

import argparse
from pathlib import Path
import re
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def contract(names, history, frames):
    """The observation section of sim2real.yaml: names, order, scales."""
    J = len(names)
    sensors = dict(joint_pos_rel=J, joint_vel=J, base_ang_vel=3, projected_gravity=3, last_action=J, reference_orientation=6)
    goal = dict(future_root_displacement=3, future_root_orientation=6, future_root_linear_velocity=3, future_root_angular_velocity=3,
                future_joint_pos=J, future_joint_vel=J)  # fmt: skip
    return {
        "blinkmimic": {
            "schema": "cyclo.blinkmimic.csv.v1",
            "history": {
                "layout": "frame_major",
                "terms": {k: {"scale": [1.0] * n, "clip": None, "history_length": history} for k, n in sensors.items()},
            },
            "motion_goal": {
                "frames": frames,
                "stride": 1,
                "start_offset": 1,
                "groups": [
                    {
                        "layout": "frame_major",
                        "terms": {k: {"scale": [0.1 if k == "future_joint_vel" else 1.0] * n, "clip": None} for k, n in goal.items()},
                    }
                ],
            },
            "input_name": "observations",
            "normalization_in_onnx": True,
            "reference_skip_in_onnx": True,
            "imu_frame": "pelvis",
            "motion_fps": 50.0,
            "reference_velocity": "central_difference",
        }
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--motion-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--name", required=True, help="Name of the policy; rllab_ is put in front, as ROBOTIS ships policies called dance1 and dance2"
    )
    p.add_argument(
        "--selector", type=int, default=206, help="First number on the remote control (200 + mode); the installer takes the next free ones"
    )
    args = p.parse_args()
    import torch
    import yaml

    from mimicnow.checkpoint import build_policy, load_checkpoint

    ck = load_checkpoint(args.checkpoint, "cpu")
    if ck["args"].get("robot") not in ("k1", "k1_guard"):
        raise SystemExit("Only K1 policies can be exported")
    if ck["args"].get("root_feedback", 0.0):
        raise SystemExit(
            "This policy observes its position, which the robot does not know. Train one for the robot: python k1.py train NAME"
        )
    from mimicnow.kinematics import RobotKinematics
    from mimicnow.mdp import MDP, NUM_J, OBS_DIM, XI_DIM
    from mimicnow.motion import MotionLib
    from mimicnow.robot import JOINT_NAMES, _kd, _kp, action_scale, default_joint_pos_list, motor_of
    from mimicnow.robot_runtime import PolicyInput, load_network
    from mimicnow.rotations import mat_to_quat

    policy, frames, history = build_policy(ck, "cpu")

    class Flat(torch.nn.Module):
        """One flat input: the observations of the last steps, oldest first, then the future reference."""

        def __init__(self):
            super().__init__()
            self.policy = policy

        def forward(self, observations):
            past = observations[:, : history * OBS_DIM].reshape(-1, history, OBS_DIM)
            return self.policy(past, observations[:, history * OBS_DIM :])

    network, size = Flat().eval(), history * OBS_DIM + frames * (15 + 2 * NUM_J)
    default = default_joint_pos_list()
    motors = [motor_of(n)[2] for n in JOINT_NAMES]
    config = {
        "policy_joints": list(JOINT_NAMES),
        "step_dt": 0.02,
        "joint_properties": {
            n: {
                "default_position": float(d),
                "stiffness": round(float(_kp(m)), 6),
                "damping": round(float(_kd(m)), 6),
                "position_limit": None,
            }
            for n, d, m in zip(JOINT_NAMES, default, motors)
        },
        "commands": {},
        "actions": {
            "joint_pos": {"clip": None, "scale": [round(float(action_scale(n)), 9) for n in JOINT_NAMES], "offset": "default_position"}
        },
        "observations": contract(JOINT_NAMES, history, frames),
    }
    kin = RobotKinematics("cpu")
    motion = MotionLib(args.motion_dir, kin, "cpu")
    mdp = MDP(kin, motion, torch.tensor(default))
    out, header = Path(args.out_dir), ",".join(["x", "y", "z", "qx", "qy", "qz", "qw", *JOINT_NAMES])
    behaviors, states, table = {}, {}, {}
    asset = f"rllab_{args.name}"
    folder = out / "mimic" / asset
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "exported").mkdir(parents=True)
    (folder / "params").mkdir()
    (folder / "params/sim2real.yaml").write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=None, width=140))
    model = folder / "exported/policy.onnx"
    torch.onnx.export(network, (torch.zeros(1, size),), str(model), input_names=["observations"], output_names=["actions"], opset_version=18,
                      dynamo=False, dynamic_axes={"observations": {0: "batch"}, "actions": {0: "batch"}})  # fmt: skip
    run = load_network(model)
    for k, name in enumerate(motion.names):
        first, count = int(motion.clip_start[k]), int(motion.clip_len[k])
        s = motion.states[first : first + count].cpu().double()
        quat = mat_to_quat(s[:, 3:12].reshape(-1, 3, 3))
        rows = torch.cat((s[:, :3], quat[:, [1, 2, 3, 0]], s[:, 18 : 18 + NUM_J]), 1).numpy()
        np.savetxt(folder / f"params/{name}.csv", rows, delimiter=",", fmt="%.9f", header=header, comments="")
        # The robot's own way to build the input against the training's, along the whole motion with the reference as the robot's state.
        robot = PolicyInput(folder / "params/sim2real.yaml", folder / f"params/{name}.csv")
        past, worst_input, worst_action, action = None, 0.0, 0.0, torch.zeros(1, NUM_J)
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for i in range(min(count, 500)):
                f = torch.tensor([first + i])
                p_, R, v, w, q, qd = (x.clone() for x in motion.ref_state(f))
                q, qd = q + 0.1 * torch.randn(q.shape, generator=generator), qd + torch.randn(qd.shape, generator=generator)
                o = mdp.obs((p_, R, v, w, q, qd), action, torch.zeros(1, XI_DIM), f)
                past = o.unsqueeze(1).repeat(1, history, 1) if past is None else torch.cat((past[:, 1:], o.unsqueeze(1)), 1)
                goal = motion.goal(f, frames)
                gyro = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
                x = robot(mat_to_quat(R).double().numpy(), gyro.double().numpy(), q.double().numpy(), qd.double().numpy())
                ours = torch.cat((past.flatten(1), goal), 1)
                action = policy(past, goal)
                robot.target(action.numpy())
                worst_input = max(worst_input, float(np.abs(x - ours.numpy()).max()))
                worst_action = max(worst_action, float(np.abs(run(x) - action.numpy()).max()))
        print(f"{name}: {count / 50:.1f} s; largest difference to the training side: input {worst_input:.1e}, action {worst_action:.1e}")
        if worst_input > 2e-2 or worst_action > 2e-2:
            raise SystemExit("The exported policy does not reproduce the original")
        ready = torch.tensor(default).double().numpy()
        for moment, row in (("starts", rows[0]), ("ends", rows[-1])):
            away = np.degrees(np.abs(row[7:] - ready))
            print(f"  {moment} with {JOINT_NAMES[away.argmax()]} {away.max():.0f} deg away from the robot's ready pose")
        state = "Mimic" + "".join(w.capitalize() for w in re.split("[-_]", asset if len(motion.names) == 1 else f"{asset}_{name}"))
        behavior = f"mimic_{asset}" if len(motion.names) == 1 else f"mimic_{asset}_{name}"
        behaviors[behavior] = {"kind": "mimic", "asset": f"mimic/{asset}", "motion": f"{name}.csv"}
        states[state] = {"parent": "Mimic", "run": behavior}
        table[args.selector + k] = state
    entries = {"selectors": {"mimic_selector": {"table": table}}, "state_machine": {"states": states}, "state_behaviors": behaviors}
    text = "# Entries for the sections of the same name in ai_sapiens_sim2real/config/k1_config.yaml; install.py adds them.\n"
    (out / f"{asset}_config.yaml").write_text(text + yaml.safe_dump(entries, sort_keys=False))
    shutil.copyfile(ROOT / "tools/install_robot_policy.py", out / "install.py")
    shutil.copyfile(ROOT / "tools/deploy_robot_policy.py", out / "deploy.py")
    for old in out.glob("test_*.*"):  # results of an earlier policy
        old.unlink()
    print(f"Robot files: {out}\nMotions: " + ", ".join(states))


if __name__ == "__main__":
    main()
