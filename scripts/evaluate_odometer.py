#!/usr/bin/env python3
"""Drift of a root_feedback policy over a whole motion: exact position, no position, and learned odometers.

    scripts/evaluate_odometer.py --checkpoint runs/<run>/final.pt --motion-dir DIR --odometer a.pt [b.pt ...] --output result.json

Every case runs in its own environments of one simulation, from the first frame to the last. "clean" is the evaluator's
physics; "noise" adds the sensor noise of the training; "random" adds noise, friction 0.3-1.2, joint offsets of 0.01 rad and a
shifted torso mass centre (all as in the training). Drift: horizontal distance of the pelvis to the reference until a failure.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--motion-dir", required=True)
    p.add_argument("--odometer", nargs="+", default=[])
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=1)
    from isaaclab.app import add_launcher_args
    add_launcher_args(p)
    args = p.parse_args()
    import torch
    from isaaclab.app import launch_simulation
    dev = "cuda:0"
    ck = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    a, arch = ck["args"], ck["architecture"]
    os.environ["MIMICNOW_ROBOT"], os.environ["MIMICNOW_ROOT_FEEDBACK"] = a["robot"], str(a["root_feedback"])
    from mimicnow import start_state
    from mimicnow.env import TrackingSim, make_sim
    from mimicnow.kinematics import RobotKinematics
    from mimicnow.mdp import GOAL_DIM, MAX_STEP_REWARD, MDP, NUM_J, OBS_DIM, XI_COM
    from mimicnow.motion import MotionLib
    from mimicnow.networks import Policy
    from mimicnow.odometer import Odometer
    from mimicnow.robot import default_joint_pos_list
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    default_q = torch.tensor(default_joint_pos_list(), device=dev)
    kin = RobotKinematics(dev)
    motion = MotionLib(args.motion_dir, kin, dev, reserve_gib=1.)
    mdp = MDP(kin, motion, default_q)
    K, Hh = a["goal_frames"], a["hist"]
    pi = Policy(OBS_DIM, GOAL_DIM * K, hist=Hh, hidden=tuple(arch["policy_hidden"]), action_prior=arch["action_prior"],
                action_prior_rho=arch["action_prior_rho"]).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    count = {"clean": 4, "noise": 16, "random": 48}
    cases = [(s, k) for s in ["exact", "none", *args.odometer] for k in count]
    rows, N = {}, 0
    for c in cases:
        rows[c] = slice(N, N + count[c[1]])
        N += count[c[1]]
    where = lambda f: torch.cat([torch.full((count[c[1]],), bool(f(c)), device=dev) for c in cases])  # noqa: E731
    noisy, rand, none = where(lambda c: c[1] != "clean"), where(lambda c: c[1] == "random"), where(lambda c: c[0] == "none")
    source = {s: where(lambda c, s=s: c[0] == s) for s in args.odometer}
    sim_cfg = make_sim(dev)
    with launch_simulation(sim_cfg, {}), torch.no_grad():
        env = TrackingSim(sim_cfg, N, motion, mdp, eval_mode=True)
        # the ground's friction is the lowest of the range, since the simulator takes the larger one of a contact pair
        import warp as wp
        model = env.sim.backend_manager.get_model()
        wp.to_torch(model.shape_material_mu)[wp.to_torch(model.shape_body) < 0] = 0.3
        n = int(rand.sum())
        # the same random robots in every case, so that the cases are comparable
        copies = n // count["random"]
        one = torch.rand(count["random"], env.xi.shape[1], device=dev).repeat(copies, 1)
        half = torch.tensor([0.025, 0.05, 0.05], device=dev)
        env.xi[rand, 0] = 0.3 + 0.9 * one[:, 0]
        env.xi[rand, 1:XI_COM] = 0.02 * one[:, 1:XI_COM] - 0.01
        env.xi[rand, XI_COM:] = (2 * one[:, XI_COM:] - 1) * half
        com = env.robot.data.body_com_pose_b.torch[:, env.torso_id, :3].clone()
        env.robot.set_coms_index(coms=(com + env.xi[:, XI_COM:]).unsqueeze(1), body_ids=[env.torso_id])
        env._apply_friction()
        start_state.install(env, kin, a["start_gap"])
        everyone = torch.arange(N, device=dev)
        env.done_eval[:] = env.failed_eval[:] = False
        env.reset(everyone, motion.clip_start[:1].expand(N).clone())
        odos = {s: Odometer(s, N, kin, motion, default_q, dev) for s in args.odometer}
        for odo in odos.values():
            odo.reset(everyone, env.state()[0])
        T = int(motion.clip_len[0]) - 1
        drift, off, alive_log = (torch.zeros(T, N, device=dev) for _ in range(3))
        ret, body, hist = torch.zeros(N, device=dev), torch.zeros(N, device=dev), None
        for t in range(T):
            o = mdp.obs(env.state(), env.a_prev, env.xi, env.f)
            o = torch.where(noisy[:, None], mdp.add_noise(o), o)
            x = o.clone()
            x[none, -3:] = 0.
            before = env.state()[0][:, :2]
            for s, odo in odos.items():
                x = torch.where(source[s][:, None], odo.update(o, env.f), x)
                off[t] = torch.where(source[s], (odo.p - before).norm(dim=-1), off[t])
            hist = x.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], x.unsqueeze(1)), 1)
            alive = ~env.done_eval
            out = env.step(pi(hist, motion.goal(env.f, K)))
            env.f.clamp_(max=int(motion.clip_end[0]) - 1)
            alive_log[t] = alive & ~out["term"]
            ret += torch.where(alive, out["r"], 0.)
            body += torch.where(alive, out["terms"]["e_body_pos"], 0.)
            drift[t] = (env.state()[0][:, :2] - motion.root_p[env.f][:, :2]).norm(dim=-1)
    steps = alive_log.sum(0).clamp_min(1)
    failed = env.failed_eval
    last = (steps - 1).long()
    mean, end = (drift * alive_log).sum(0) / steps, drift.gather(0, last[None])[0]
    peak, off_end = (drift * alive_log).amax(0), off.gather(0, last[None])[0]
    result = []
    for c, r in rows.items():
        result.append({"position": c[0], "physics": c[1], "runs": count[c[1]], "failed": int(failed[r].sum()),
                       "norm_return": float((ret[r] / (T * MAX_STEP_REWARD)).mean()), "body_rmse_cm": float(100 * (body[r] / steps[r]).sqrt().mean()),
                       "drift_mean_cm": float(100 * mean[r].mean()), "drift_end_cm": float(100 * end[r].mean()),
                       "drift_end_worst_cm": float(100 * end[r].max()), "drift_max_cm": float(100 * peak[r].mean()),
                       "drift_max_worst_cm": float(100 * peak[r].max()), "estimate_error_end_cm": float(100 * off_end[r].mean())})
        print(f"{Path(c[0]).stem:12s} {c[1]:7s}" + " ".join(f"{k} {v:.3f}" if k == "norm_return" else f"{k} {v:.1f}" for k, v in result[-1].items()
                                                      if not isinstance(v, str)), flush=True)
    Path(args.output).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
