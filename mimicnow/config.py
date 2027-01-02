"""Training configuration. The defaults of the method are those of the paper (G1, 129,514 clips);
configs/mimicnow_k1.yaml has the ones for the K1. scripts/train.py turns a YAML config into these flags."""
import argparse


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    # Run
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_dir", default='runs/run', help='Run directory')
    p.add_argument("--max_wall_seconds", type=float, default=900.0, help='Budget [s] from process start to the hand-in checkpoint')
    p.add_argument("--iterations", type=int, default=250000, help='Upper bound on iterations (the budget ends the run)')
    p.add_argument("--checkpoint_seconds", type=float, nargs='*', default=[], help='Process times [s] at which to also save at_XXXXs.pt (+ _live)')
    p.add_argument("--log_every", type=int, default=50)
    # Benchmark and data
    p.add_argument("--robot", default="k1", choices=("k1", "k1_guard"))
    p.add_argument("--motion_dir", default='data/k1_motions/store')
    p.add_argument("--adaptive_actor_taxonomy", default='configs/curricula/k1_categories.json')
    # Feasible start states (P_init)
    p.add_argument("--start_gap", type=float, default=0.01, help="Feasible start states: legs closer than this [m] at a clip's first frame are moved apart")
    # Environments, collection and replay
    p.add_argument("--num_envs", type=int, default=4320)
    p.add_argument("--validation_envs", type=int, default=256, help="Held-out environments (the local search's)")
    p.add_argument("--max_episode_steps", type=int, default=1000)
    p.add_argument("--buffer_steps", type=int, default=1000)
    p.add_argument("--utd", type=float, default=0.4, help='Updates per vectorized simulator step')
    p.add_argument("--warmup_steps", type=int, default=64)
    p.add_argument("--action_noise", type=float, default=0.1)
    p.add_argument("--action_noise_share", type=float, default=0.5, help='Share of environments that collect with action noise')
    p.add_argument("--replay_archive_levels", type=int, default=6)
    p.add_argument("--replay_archive_chunks", type=int, default=4)
    p.add_argument("--replay_archive_chunk_steps", type=int, default=16)
    p.add_argument("--replay_archive_mix", type=float, default=0.15, help='Share of replay draws from the archive')
    # Networks
    p.add_argument("--policy_hidden", type=int, nargs='+', default=[2048, 1024, 512, 256])
    p.add_argument("--wm_hidden", type=int, nargs='+', default=[2048, 2048, 2048])
    p.add_argument("--goal_frames", type=int, default=10)
    p.add_argument("--hist", type=int, default=10)
    p.add_argument("--action_prior", default='reference_pd')
    p.add_argument("--action_prior_rho", type=float, default=0.25)
    # Matmul precision: the method's values need FP8 tensor cores (CUDA compute capability 8.9 or newer)
    p.add_argument("--fp8", action=argparse.BooleanOptionalAction, default=True, help='FP8 matmuls in the world model and the actor graph')
    p.add_argument("--amp_dtype", choices=['bf16', 'fp32'], default='bf16', help='Autocast dtype of the MLP matmuls')
    # World model
    p.add_argument("--wm_window", type=int, default=8)
    p.add_argument("--wm_batch", type=int, default=2048)
    p.add_argument("--wm_batches", type=int, default=10, help='World-model batches per iteration')
    p.add_argument("--wm_batches_after_warmup", type=int, default=4)
    p.add_argument("--wm_batch_switch_iter", type=float, default=1500.0)
    p.add_argument("--wm_only_iters", type=float, default=250.0, help='Iterations of world-model fitting before the actor starts')
    p.add_argument("--wm_semi_implicit", type=float, default=0.625)
    p.add_argument("--wm_body_loss", type=float, default=1.0)
    # Actor and critic
    p.add_argument("--horizon", type=int, default=32, help='Imagined steps per actor rollout')
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--pi_batch", type=int, default=1024)
    p.add_argument("--critic_epochs", type=int, default=2)
    p.add_argument("--critic_minibatches", type=int, default=4)
    p.add_argument("--critic_smoothness", type=float, default=0.001)
    p.add_argument("--adjoint_clip", type=float, default=3.0)
    p.add_argument("--actor_memory_share", type=float, default=0.25)
    p.add_argument("--adaptive_actor_share", type=float, default=0.1)
    # Learning rates and schedule (units of t1)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--policy_lr", type=float, default=0.0006)
    p.add_argument("--critic_lr_multiplier", type=float, default=3.0)
    p.add_argument("--encoder_lr_multiplier", type=float, default=0.1)
    p.add_argument("--lr_decay_iters", type=int, default=250000)
    p.add_argument("--lr_boost", type=float, default=3.0, help='LR factor until t1')
    p.add_argument("--state_half", type=float, default=0.82, help='t1: the number of failing clips falls to this share of its peak')
    p.add_argument("--state_t1_max_s", type=float, default=0., help='t1 at the latest after this many seconds (0: 80%% of the budget); for one or two clips that stay hard')
    p.add_argument("--state_boost_end", type=float, default=1.2, help='LR boost back to 1x by this multiple of t1, then 1/t decay')
    # Self-clearance costs in the imagined objective
    p.add_argument("--leg_clearance", type=float, default=1.0)
    p.add_argument("--leg_clearance_margin", type=float, default=0.05)
    p.add_argument("--admissible_cost", type=float, default=0.1)
    p.add_argument("--admissible_margin", type=float, default=0.01)
    p.add_argument("--admissible_floor", type=float, default=0.01)
    # World-model exams
    p.add_argument("--certify_at_t1", type=float, default=1.0, help='First exam at this multiple of t1')
    p.add_argument("--screen_evidence_every_s", type=float, default=60.0, help='Seconds between exams (and between screens before t1)')
    p.add_argument("--screen_evidence_half", type=float, default=0.95, help='t0: screens start when the failing clips fall to this share of their peak')
    p.add_argument("--certify_wm_exam", type=float, default=0.6, help='A clip fails the exam above this risk')
    p.add_argument("--certify_screen_segment", type=int, default=500)
    p.add_argument("--certify_screen_runup", type=int, default=100)
    # Resets: review, reverse bisection, carried states
    p.add_argument("--failure_review_share", type=float, default=0.6)
    p.add_argument("--failure_review_levels", type=int, default=2)
    p.add_argument("--review_recent", type=int, default=3, help='Review candidates: segments flagged in any of the last this many exams')
    # Local search
    p.add_argument("--search_groups", type=int, default=32)
    p.add_argument("--search_variants", type=int, default=8)
    p.add_argument("--search_horizon", type=int, default=32)
    p.add_argument("--search_push", type=int, default=8)
    p.add_argument("--search_sigma", type=float, default=1.0)
    p.add_argument("--search_opening_share", type=float, default=0.5)
    # Hand-in
    p.add_argument("--handin_ema_halflife", type=float, default=150.0, help='Hand-in = EMA of the policy weights with this half-life [actor updates]')
    p.add_argument("--handin_ema_start_s", type=float, default=300.0)
    # Read by other modules (the method's fixed values)
    p.add_argument("--actor_eps", type=float, default=1e-08)
    p.add_argument("--actor_spike_scale", type=float, default=2.0)
    p.add_argument("--actor_spike_window", type=int, default=200)
    p.add_argument("--critic_target_tau", type=float, default=0.005)
    p.add_argument("--soap_precondition_every", type=int, default=50)
    p.add_argument("--train_term_height", type=float, default=0.25)
    p.add_argument("--train_term_tilt", type=float, default=0.8)
    # Training reward (the evaluator always scores with the defaults)
    p.add_argument("--reward_linvel_std", type=float, default=1.0, help="Tolerance of the body velocities [m/s]; lower asks for livelier hops")
    p.add_argument("--reward_action_rate", type=float, default=-0.1)
    p.add_argument("--reward_root_pos_std", type=float, default=0.3, help="Tolerance of the root position [m]")
    p.add_argument("--reward_foot_contact", type=float, default=0., help="Weight of the foot contact term (0: off, as in the paper)")
    p.add_argument("--command_delay_ms", type=float, default=0., help="Commands reach the motors up to this many ms late, at most one control step of 20 ms; every environment has its own delay (0: off, as in the paper)")
    p.add_argument("--floor_tilt", type=float, default=0., help="The floor is tilted by up to this many degrees in any direction, differently in every environment; a fifth of them stay level (0: off, as in the paper)")
    p.add_argument("--reward_joint_speed", type=float, default=0., help="Weight of the cost of joints faster than 80%% of their motor's limit (0: off, as in the paper)")
    p.add_argument("--reward_impact", type=float, default=0., help="Weight of the cost of hips, trunk and head coming down on the floor faster than 0.5 m/s, for rolls (0: off, as in the paper)")
    p.add_argument("--reward_impact_guard", type=float, default=0., help="The same for the surface of a guard (shapes named guard_*), which reaches the floor first (0: off, as in the paper)")
    p.add_argument("--reward_impact_feet", type=float, default=0., help="The same for the soles coming down faster than 1.2 m/s (0: off, as in the paper)")
    p.add_argument("--reward_impact_hands", type=float, default=0., help="The same for the hands coming down faster than 0.8 m/s (0: off, as in the paper)")
    p.add_argument("--entry_states", default="", help="States of a running policy (.npz, mimicnow/running_starts.py): episodes of clips named *_entry start in them")
    p.add_argument("--entry_share", type=float, default=0.5, help="Share of all training resets that start so")
    p.add_argument("--reward_torque", type=float, default=0., help="Weight of the cost of commands that ask a motor for more than 90%% of its torque limit (0: off, as in the paper)")
    p.add_argument("--reward_symmetry", type=float, default=0., help="Weight of the cost of legs, waist or pelvis that are not left-right symmetric where the reference is (0: off, as in the paper)")
    p.add_argument("--init_policy", default="", help="Continue from the policy of this checkpoint; the world model and the critic are not saved and start anew")
    p.add_argument("--critic_only_iters", type=int, default=0, help="Iterations after wm_only_iters that fit the critic and keep the policy (for init_policy)")
    p.add_argument("--root_feedback", type=float, default=0., help="Observe the horizontal offset to the reference root, up to this many metres (0: off)")
    return p


def parse_args(argv=None, extend=None):
    """Parse and check; ``extend(parser)`` adds e.g. the simulator launcher flags."""
    p = build_parser()
    if extend is not None:
        extend(p)
    args = p.parse_args(argv)
    if not 0 <= args.command_delay_ms <= 20:
        p.error("command_delay_ms has to be between 0 and 20")
    if not 0 <= args.floor_tilt <= 15:
        p.error("floor_tilt has to be between 0 and 15")
    if args.hist != 10 or args.goal_frames != 10:
        p.error("The benchmark's observation protocol needs hist=10 and goal_frames=10")
    if args.search_groups * args.search_variants != args.validation_envs:
        p.error("The local search needs validation_envs = search_groups x search_variants")
    args.imagination_steps = args.horizon  # control steps covered by one imagined rollout
    return args
