#!/usr/bin/env python3
"""Train the learned odometer (mimicnow/odometer.py) of a policy with root_feedback.

    scripts/train_odometer.py collect --checkpoint runs/<run>/final.pt --motion-dir DIR --output data.pt [--odometer odometer.pt]
    scripts/train_odometer.py fit --data data.pt [more.pt ...] --output odometer.pt

``collect`` runs the policy in the randomized training simulator (friction, joint offsets, torso mass centre, start states;
sensor noise in half of the environments). Without --odometer the policy observes its position with a slowly changing
error, so that it also makes the corrections an estimate will cause; with --odometer it observes that estimate.
``fit`` minimizes the error of every step and of the summed motion over windows of --window steps.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def collect(args):
    import torch
    from isaaclab.app import launch_simulation

    dev = "cuda:0"
    from mimicnow.checkpoint import build_policy, load_checkpoint

    ck = load_checkpoint(args.checkpoint, dev)
    from mimicnow import start_state
    from mimicnow.env import TrackingSim, make_sim
    from mimicnow.kinematics import RobotKinematics
    from mimicnow.mdp import MDP, NUM_J
    from mimicnow.motion import MotionLib
    from mimicnow.odometer import Odometer, OdometerNet, with_offset
    from mimicnow.robot import default_joint_pos_list

    torch.manual_seed(args.seed)
    default_q = torch.tensor(default_joint_pos_list(), device=dev)
    kin = RobotKinematics(dev)
    motion = MotionLib(args.motion_dir, kin, dev, reserve_gib=1.0)
    mdp = MDP(kin, motion, default_q)
    N, T = args.envs, args.steps
    pi, K, Hh = build_policy(ck, dev)
    odo_ck = args.odometer or {
        "hidden": (8,),
        "state": OdometerNet((8,)).state_dict(),
    }  # without one: only its filter is used
    data = {k: torch.zeros(T, N, *s) for k, s in dict(x=(3 * NUM_J + 6,), R=(3, 3), points=(10, 3), p=(2,)).items()}
    data["fresh"] = torch.zeros(T, N, dtype=torch.bool)
    sim_cfg = make_sim(dev)
    with launch_simulation(sim_cfg, {}), torch.no_grad():
        env = TrackingSim(sim_cfg, N, motion, mdp, max_episode_steps=args.episode)
        start_state.install(env, kin, ck["args"]["start_gap"])
        everyone = torch.arange(N, device=dev)
        first = motion.clip_start[torch.randint(len(motion.names), (N,), device=dev)]
        length = motion.clip_len[0]  # uniform over the motion, not the training curriculum
        pick = lambda ids: first[ids] + (torch.rand(len(ids), device=dev) * (length - 60)).long()  # noqa: E731
        odo = Odometer(odo_ck, N, kin, motion, default_q, dev)
        env.reset(everyone, pick(everyone))
        odo.reset(everyone, env.state()[0])
        # staggered episode ends, so that every part of an episode is seen all the time
        env.ep_step[:] = torch.randint(args.episode // 2, (N,), device=dev)
        noisy = (everyone % 2 == 0)[:, None]
        slip, hist, falls, started = torch.zeros(N, 2, device=dev), None, 0, time.monotonic()
        fresh = torch.ones(N, dtype=torch.bool, device=dev)
        for t in range(T):
            S = env.state()
            o = mdp.obs(S, env.a_prev, env.xi, env.f)
            o = torch.where(noisy, mdp.add_noise(o), o)
            est = odo.update(o, env.f)
            if not args.odometer:
                slip = torch.where(
                    torch.rand(N, 1, device=dev) < 0.005,
                    0.12 * torch.randn(N, 2, device=dev),
                    slip + 0.003 * torch.randn(N, 2, device=dev),
                )
                est = with_offset(o, motion.root_p[env.f][:, :2] - S[0][:, :2] - slip, odo.R[:, -1])
            for k, v in dict(
                x=o[:, : 3 * NUM_J + 6], R=odo.R[:, -1], points=odo.points[:, -1], p=S[0][:, :2], fresh=fresh
            ).items():
                data[k][t] = v.cpu()
            hist = (
                est.unsqueeze(1).repeat(1, Hh, 1)
                if hist is None
                else torch.where(fresh[:, None, None], est.unsqueeze(1), torch.cat((hist[:, 1:], est.unsqueeze(1)), 1))
            )
            fresh = env.step(pi(hist, motion.goal(env.f, K)))
            falls += int(fresh["term"].sum())
            fresh = fresh["done"].clone()
            ids = fresh.nonzero().flatten()
            if len(ids):
                env.reset(ids, pick(ids))
                odo.reset(ids, env.state()[0][ids])
    torch.save(data, args.output)
    print(
        json.dumps(
            {
                "steps": N * T,
                "episodes": int(data["fresh"].sum()),
                "falls": falls,
                "seconds": round(time.monotonic() - started, 1),
                "output": args.output,
            }
        ),
        flush=True,
    )


def fit(args):
    import torch

    os.environ["MIMICNOW_ROBOT"], os.environ["MIMICNOW_ROOT_FEEDBACK"] = args.robot, "0.3"
    from mimicnow.mdp import NUM_J
    from mimicnow.odometer import HIST, OdometerNet

    dev = "cuda:0"
    torch.manual_seed(args.seed)
    L = args.window + HIST - 1
    sets = []
    for path in args.data:
        d = torch.load(path, weights_only=True)
        T, N = d["fresh"].shape
        q, qd, rest = d["x"].split((NUM_J, NUM_J, NUM_J + 6), -1)
        x = torch.cat((q, 0.1 * qd, rest, d["points"].flatten(2)), -1)
        held = max(N // 16, 2)

        def windows(length, envs, d=d, T=T, N=N, held=held):
            # first steps of all windows of `length` that no reset interrupts (a reset may be the first step itself)
            c = torch.cat((torch.zeros(1, N, dtype=torch.long), d["fresh"].long().cumsum(0)))
            ok = (c[length:] - c[1 : T - length + 2]) == 0
            t, n = ok.nonzero(as_tuple=True)
            keep = (n < N - held) if envs == "train" else (n >= N - held)
            return torch.stack((t[keep], n[keep]), 1)

        sets.append(
            dict(
                x=x.to(dev),
                R=d["R"].to(dev),
                points=d["points"].to(dev),
                p=d["p"].to(dev),
                windows=windows,
                held=held,
                path=path,
            )
        )
    train = [s["windows"](L, "train").to(dev) for s in sets]
    net = OdometerNet(tuple(args.hidden)).to(dev)
    flat = torch.cat([s["x"][:, : -s["held"]][::7].flatten(0, 1) for s in sets])
    net.mean.copy_(flat.mean(0))
    net.std.copy_(flat.std(0).clamp_min(1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, args.steps, pct_start=0.05)
    ema = {k: v.clone() for k, v in net.state_dict().items()}

    def windowed(s, ids, length):
        """Estimated and true displacement per step (batch, length - HIST + 1, 2)."""
        t = ids[:, :1] + torch.arange(length, device=dev)
        n = ids[:, 1:].expand_as(t)
        cut = lambda v: v.unfold(1, HIST, 1).movedim(-1, 2)  # noqa: E731
        est = net(cut(s["x"][t, n]), cut(s["R"][t, n]), cut(s["points"][t, n]))[..., :2]
        p = s["p"][t, n]
        return est, p[:, HIST - 1 :] - p[:, HIST - 2 : -1]

    started = time.monotonic()
    for step in range(args.steps):
        loss = 0.0
        for s, w in zip(sets, train):
            ids = w[torch.randint(len(w), (args.batch // len(sets),), device=dev)]
            est, true = windowed(s, ids, L)
            e = est - true
            loss = loss + (1e4 * e.square().sum(-1).mean() + args.sum_weight * e.sum(1).square().sum(-1).mean()) / len(
                sets
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k].lerp_(v, 0.002) if v.is_floating_point() else None
        if step % 1000 == 0 or step == args.steps - 1:
            print(f"step {step} loss {float(loss):.4f} {time.monotonic() - started:.0f} s", flush=True)
    net.load_state_dict(ema)
    torch.save(
        {"hidden": tuple(args.hidden), "state": net.state_dict(), "data": args.data, "steps": args.steps}, args.output
    )
    # held-out environments: distance between the summed and the true motion after 2 s and 20 s
    with torch.no_grad():
        for s in sets:
            for seconds in (2, 20):
                length = 50 * seconds + HIST - 1
                w = s["windows"](length, "held")
                if not len(w):
                    continue
                w = w[torch.randperm(len(w))[:2000]].to(dev)
                e = torch.cat([(lambda r: (r[0] - r[1]).sum(1))(windowed(s, b, length)) for b in w.split(50)])
                err, noisy = 100 * e.norm(dim=-1), w[:, 1] % 2 == 0
                print(
                    f"{Path(s['path']).stem}: error after {seconds} s: clean {err[~noisy].mean():.2f} cm, with sensor noise {err[noisy].mean():.2f} cm, "
                    f"mean error vector {[round(100 * x, 2) for x in e.mean(0).tolist()]} cm ({len(w)} windows)",
                    flush=True,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--motion-dir", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--odometer")
    c.add_argument("--envs", type=int, default=2048)
    c.add_argument("--steps", type=int, default=2000)
    c.add_argument("--episode", type=int, default=1500, help="Longest episode [steps]")
    c.add_argument("--seed", type=int, default=0)
    from isaaclab.app import add_launcher_args

    add_launcher_args(c)
    f = sub.add_parser("fit")
    f.add_argument("--data", nargs="+", required=True)
    f.add_argument("--output", required=True)
    f.add_argument("--robot", default="k1")
    f.add_argument("--hidden", type=int, nargs="+", default=[512, 256])
    f.add_argument("--window", type=int, default=100, help="Steps of the summed error")
    f.add_argument("--sum-weight", type=float, default=1e4)
    f.add_argument("--batch", type=int, default=256)
    f.add_argument("--steps", type=int, default=8000)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    {"collect": collect, "fit": fit}[args.command](args)


if __name__ == "__main__":
    main()
