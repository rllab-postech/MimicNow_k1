# Changes to MimicNow

Compared with [wangyenjen/MimicNow](https://github.com/wangyenjen/MimicNow) at commit 21462c9. Later commits, up to 9f7462d, change only its README and notices; the notices are taken over in
`NOTICE` and `THIRD_PARTY_NOTICES.md`.

**The K1 instead of the Unitree G1.** The robot's values moved from `mimicnow/robot.py` to `robot_k1.py` (`robot: k1`, or `k1_guard` for a K1 with added parts); sizes that were
fixed to 29 joints follow the robot. Removed: the G1's model (`data/g1_*`), policies (`checkpoints/mimicnow_seed*.pt`) and config (`configs/mimicnow.yaml`), and the tools and clip
list for the BONES-SEED motions (`tools/download_bones_seed.py`, `prepare_bones_seed.py`, `prepare_curricula.py`). They are in the original.

**New training options**, off by default: `root_feedback`, `reward_root_pos_std`, `reward_linvel_std`, `reward_action_rate`, `reward_foot_contact`, `reward_joint_speed`, `reward_impact`, `state_t1_max_s`, `command_delay_ms`,
`reward_impact_guard`, `reward_impact_feet`, `reward_impact_hands`, `reward_torque`, `reward_symmetry`, `init_policy`, `critic_only_iters`, `floor_tilt`, `entry_states`, `entry_share`.
The world model and the critic have three more inputs, the delay of `command_delay_ms` and the two of `floor_tilt`, also when these are off.

**`scripts/evaluate.py --states-dir`** also saves how the robot moved, for a video of the very run that was scored.

**GPUs without FP8** keep every layer in bf16 without a config change.

**K1 model** (`data/k1_description`, `data/k1_usd`): from ROBOTIS-GIT/ai_sapiens; visual geometry, actuators and sensors removed, converted to USD.

Modified files of the original:

- `.gitignore`
- `README.md`
- `mimicnow/action_prior.py`
- `mimicnow/actor_critic.py`
- `mimicnow/adaptive_actor_replay.py`
- `mimicnow/body_positions.py`
- `mimicnow/buffer.py`
- `mimicnow/collector.py`
- `mimicnow/compact_motion.py`
- `mimicnow/config.py`
- `mimicnow/env.py`
- `mimicnow/fp8.py`
- `mimicnow/kinematics.py`
- `mimicnow/local_search.py`
- `mimicnow/masked_reset.py`
- `mimicnow/mdp.py`
- `mimicnow/motion.py`
- `mimicnow/networks.py`
- `mimicnow/robot.py`
- `mimicnow/runtime.py`
- `mimicnow/self_collision.py`
- `mimicnow/start_state.py`
- `mimicnow/symmetry.py`
- `mimicnow/train.py`
- `mimicnow/world_learner.py`
- `scripts/evaluate.py`
- `scripts/train.py`
- `scripts/warm_cache.py`
- `tools/fit_body_gaps.py`
- `tools/fit_leg_gap.py`

All other files that the original does not have are new.
