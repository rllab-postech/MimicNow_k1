# Changes to MimicNow

Compared with [wangyenjen/MimicNow](https://github.com/wangyenjen/MimicNow) at commit 21462c9. Later commits, up to 9f7462d, change only its README and notices; they are taken over in
`NOTICE`, `THIRD_PARTY_NOTICES.md` and `docs/MIMICNOW.md`.

**Robot selection** (`robot: g1 | k1 | k1_guard` in the config). The robot's values moved from `mimicnow/robot.py` to `robot_g1.py`; `robot_k1.py` is new. Sizes that were fixed
to 29 joints now follow the robot.

**New training options**, off by default: `root_feedback`, `reward_root_pos_std`, `reward_linvel_std`, `reward_action_rate`, `reward_foot_contact`, `reward_joint_speed`, `reward_impact`, `state_t1_max_s`, `command_delay_ms`.
For the last one the world model and the critic have one more input, the delay, also when it is off.

**`scripts/evaluate.py --states-dir`** also saves how the robot moved, for a video of the very run that was scored.

**GPUs without FP8** keep every layer in bf16 without a config change.

**K1 model** (`data/k1_description`, `data/k1_usd`): from ROBOTIS-GIT/ai_sapiens; visual geometry, actuators and sensors removed, converted to USD.

Modified files of the original:

- `.gitignore`
- `README.md`
- `mimicnow/action_prior.py`
- `mimicnow/actor_critic.py`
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
- `tools/fit_body_gaps.py`
- `tools/fit_leg_gap.py`
- `tools/prepare_bones_seed.py`

All other files that the original does not have are new.
