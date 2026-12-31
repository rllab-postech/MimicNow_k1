> This is the README of the original [MimicNow](https://github.com/wangyenjen/MimicNow), kept unchanged (as of 31 December 2026, commit 9f7462d). Paths are relative to the repository root.

# MimicNow: Full-Coverage, Large-Scale Motion Tracking in Minutes via World-Model Curricula

[Project page](https://mimicnow.github.io) · [Paper](https://arxiv.org/abs/2612.39768)

<p align="center"><img src="https://raw.githubusercontent.com/wangyenjen/MimicNow/main/assets/teaser.jpg" alt="MimicNow teaser" width="100%"></p>

One motion-tracking policy for all 129,514 BONES-SEED clips on a 29-DoF Unitree G1, trained in 15 minutes on one
RTX 5090 (900 s from process start to the final checkpoint, compilation included), with self-collisions simulated in
training and evaluation. The method is described in the paper.

## Setup

```bash
tools/setup_env.sh        # Isaac Lab (Newton backend) + requirements.lock.txt in .venv
```

Requires Python 3.12 with its headers and a C compiler (kernels are compiled at start-up).

Data: BONES-SEED is gated on Hugging Face; set `HF_TOKEN`.

```bash
.venv/bin/python tools/download_bones_seed.py
.venv/bin/python tools/prepare_bones_seed.py --workers 8 --clip-indices configs/bones_seed_paper_129514_indices.txt
.venv/bin/python tools/prepare_curricula.py
```

This prepares the 129,514-clip subset of BONES-SEED (mirrors included) that the paper uses, given by clip numbers in
`configs/bones_seed_paper_129514_indices.txt`. Without `--clip-indices`, all 142,220 clips are prepared. See
`tools/README.md` for details.

## Train

```bash
.venv/bin/python scripts/warm_cache.py --cache-dir runs/code_cache     # once per machine, about 8 minutes
.venv/bin/python scripts/train.py --config configs/mimicnow.yaml --seed 0 --run-dir runs/seed0 \
    --cache-dir runs/code_cache --evaluate
```

The 900 s budget (`--max-wall-seconds`) includes compilation, so warm the cache first; the reported runs did. The
policy is written to `runs/seed0/final.pt`.

On a GPU without FP8 tensor cores (CUDA compute capability below 8.9) add `fp8: false` to the config, and
`amp_dtype: fp32` where bf16 is not native either. The schedule is in wall-clock seconds on an RTX 5090, so on a
slower card scale `--max-wall-seconds`, `screen_evidence_every_s` and `handin_ema_start_s` together.

## Evaluate

```bash
.venv/bin/python scripts/evaluate.py --checkpoint checkpoints/mimicnow_seed0.pt --output runs/eval_seed0.json
```

Every clip is played once from its first frame; a clip fails when the pelvis height error exceeds 0.25 m or the tilt
error exceeds 0.8. About 5 minutes on an RTX 5090.

## Results

`checkpoints/mimicnow_seed{0..9}.pt` are the 10 reported training runs (one per seed, 15 minutes each, the EMA
policy). Evaluated with `scripts/evaluate.py` on the 129,514-clip store prepared as above:

| seed | failed / 129,514 | normalized return |
|---|---|---|
| 0 | 0 | 0.9546 |
| 1 | 0 | 0.9540 |
| 2 | 0 | 0.9522 |
| 3 | 0 | 0.9544 |
| 4 | 0 | 0.9525 |
| 5 | 0 | 0.9532 |
| 6 | 0 | 0.9524 |
| 7 | 0 | 0.9542 |
| 8 | 0 | 0.9538 |
| 9 | 0 | 0.9535 |

0 failed clips in every run; normalized return 0.9535 ± 0.0009 (mean ± sample SD over the 10 seeds).

**Reproducibility.** Due to GPU nondeterminism and wall-clock-based training schedules, results may vary slightly
across runs.

## Community Projects

We're excited to see the community take motion tracking in new directions!

### Follow-up Research

- [XMimic](https://github.com/nico-bohlinger/xmimic) — Achieves full coverage in under a minute on a single H100 with JAX and custom GPU kernels.
- [MimicDuo](https://github.com/mimicduo/MimicDuo) — Achieves full coverage without a learned world model through differentiable physics with MotrixGrad.
- [QMimic](https://github.com/thomasbi1/qmimic) — Achieves full coverage with model-free off-policy RL and a simplified motion curriculum in 10 minutes on a single RTX 5090.

### New Embodiments & Tasks

- [Uni-MimicNow](https://github.com/DYHAI/Uni-MimicNow-Community) — Separately trained policies for 13 different robot embodiments.
- [Q1](https://github.com/DYHAI/Q1-MimicNow-Community) · [T1 Pro](https://github.com/DYHAI/t1-mimicnow-community) · [Q1 Remote](https://github.com/DYHAI/Q1-MimicNow-Community-Remote) — QyroTech Q1 and T1 Pro, with real-time gamepad control for Q1.
- [ROBOTIS K1](https://github.com/rllab-postech/MimicNow_k1) — Video-to-motion tracking by POSTECH RLLAB.
- [Hunter130](https://github.com/HunterOpensource/mimic_now) — A 25-DoF configuration with a native MJCF collision model.
- [EVT2](https://github.com/UNITYIIPP/mimicnow)
- [AGIBOT X2](https://x.com/greyandrobot/status/2136775537594921084) — A single policy for 1,546 motions, trained in 45 minutes on an RTX 3090.
- [MirrorMan](https://github.com/YeeLou/MirrorMan) — Real-time humanoid imitation from monocular video, including a MimicNow-trained policy with onboard IMU feedback.
- [RapidWM](https://github.com/RadiantForever/RapidWM_WheelLeg_RL) — Trains a multi-skill policy for each of nine wheel-legged robots, covering locomotion, jumping, and obstacle traversal, in about two minutes on a single RTX 4090 ([interactive demo](https://radiantforever.github.io/RapidWM_WheelLeg_RL/)).

### Implementations & Tools

- [Apple Silicon](https://x.com/shaomng/status/2137252310497804522) — Training on all 129,514 motions on a MacBook Pro in under three hours with MLX and Steel.
- [MimicNow.jl](https://github.com/beamiter/ReproduceEverything/blob/master/mimicnow/README.md) — Julia implementation of key MimicNow components.
- [MimicPlayground](https://github.com/jason-wjs/MimicPlayground) — Benchmarking humanoid motion trackers.
- [mimic2real](https://github.com/hhhhzl/mimic2real) — Deployment tools for humanoid motion tracking.
- [humanoid-dance](https://github.com/jixinyan/humanoid-dance) — Video-driven dance tracking across five humanoids.
- [KrumpRobot](https://github.com/arunnadarasa/quantumkrump) — Interactive G1 dance tracking with MimicNow in the browser using JavaScript and MuJoCo WebAssembly ([demo](https://arunnadarasa.github.io/quantumkrump/krumprobot-live/)).
- [Tenstorrent Blackhole](https://github.com/1c99/mimicnow-p150) — MimicNow policy inference on a Tenstorrent Blackhole P150a using TTNN.
- [RUA Embodied Robotics Hub](https://github.com/Li-Ding-PhDL/rua-embodied-robotics-hub) — GPU benchmarking and visualization of MimicNow's neural self-collision models.

### Learning Resources

- [GPU Physics Learning](https://github.com/re-define/gpu-physics-learning/blob/main/05-domain-c-gpu-rl-physics/04-mimicnow-world-model-curricula.md) — A Chinese tutorial on MimicNow with mathematical derivations, worked examples, and exercises.
- [Robot RSI Research](https://github.com/ReadbytheBeach/robot-rsi-research/blob/main/mimicnow-research/mimicnow-research.zh-CN.md) — A Chinese analysis of MimicNow's curriculum and its potential applications to other robots.

Building something with MimicNow? Feel free to open a PR to share your work!

## Citation

```bibtex
@misc{wang2026mimicnow,
  title={MimicNow: Full-Coverage, Large-Scale Motion Tracking in Minutes via World-Model Curricula},
  author={Yen-Jen Wang and Shuying Deng and Haozhe Jiang and S. Shankar Sastry and Haozhi Qi and Pieter Abbeel},
  year={2026},
  eprint={2612.39768},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.39768},
}
```

## Acknowledgements

MimicNow builds on [SuperMimic](https://github.com/hybridrobotics/supermimic). We thank the authors for their inspiring
work and [Chong Zhang](https://github.com/zita-ch) for his
[open-source reproduction](https://github.com/zita-ch/supermimic_vibed), from which we adapted parts of our simulation
infrastructure.

Training data includes Motion Data by Bones Studio ([https://bones.studio/](https://bones.studio/)). Use of the
underlying dataset is subject to the BONES Motion Capture Dataset License Agreement. MimicNow is trained and evaluated
on BONES-SEED, which is not redistributed in this repository; obtain it from Bones Studio.

We thank [@qiayuanl](https://github.com/qiayuanl) for providing the 129,514-clip BONES-SEED subset used in SuperMimic,
which we release as clip numbers in `configs/bones_seed_paper_129514_indices.txt`, and
[@nico-bohlinger](https://github.com/nico-bohlinger) for suggesting how to release this subset. We thank
[@alex-prosh](https://github.com/alex-prosh) for the setup fix and precision options ([#1](https://github.com/wangyenjen/MimicNow/pull/1), [#2](https://github.com/wangyenjen/MimicNow/pull/2)) and
[@Marviel](https://github.com/Marviel) for reporting and bisecting the Blackwell compile crash ([#3](https://github.com/wangyenjen/MimicNow/issues/3)).

The Unitree G1 model in `data/g1_description/` and `data/g1_usd/` is Unitree Robotics' `g1_29dof_rev_1_0` from
[unitree_ros](https://github.com/unitreerobotics/unitree_ros), under the BSD 3-Clause License
([data/g1_description/LICENSE](../data/g1_description/LICENSE)). Code adapted from supermimic_vibed remains under the MIT
License. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for third-party licenses and notices.

## License

Copyright 2026 The MimicNow Authors.

Released under the [Apache License 2.0](../LICENSE).
