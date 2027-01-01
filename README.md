# RLLAB K1 Motion Tracking

Whole-body motion tracking for the **ROBOTIS AI Sapiens K1** humanoid, by [RLLAB](https://github.com/rllab-postech) (Robot Learning Lab,
POSTECH). Give it a video of a person: it extracts the motion, fits it to the K1, trains a policy and shows the result in a
physics simulation.

[한국어 사용법](docs/GUIDE_ko.md) · [실제 로봇에 올리기](docs/ROBOT_ko.md) · [Results](#results) · [Credits](#credits)

![The K1 dancing Dance1 and Dance2 in simulation](docs/k1_dance.gif)

*Dance1 and Dance2, each with the motion to follow on the left and the trained policy in the physics simulation on the right.*

What this project adds on top of [MimicNow](https://github.com/wangyenjen/MimicNow), the training method it is built on:

- **The K1**: MimicNow for the 23-joint K1 Rev.3. The original's Unitree G1 is not in this repository.
- **Motions from ordinary videos**, without a mocap suit or an account: extraction, retargeting, arms and hops corrected for the K1.
- **Motions from motion capture**, for what a camera cannot see: a [dive roll](tools/mocap/README.md) out of a run, and running on.
- **Files for the real robot**: policies use only inputs that the K1 has, export to the format of ROBOTIS's `ai_sapiens_sim2real` and are tested in MuJoCo with late commands,
  sensor noise, pushes and differing robots.
- **Motions within the robot's limits**: moments that are too fast for the K1 are slowed down to 80% of what its motors can do; calmer moments catch up, so that the motion
  stays with its music. Hands that a person puts on the hips stop short of the body.
- **Long motions that stay in place** (simulation only, `--know-position`): 3 cm from the start after 4 min 41 s, instead of half a metre or more; with a **learned
  odometer** instead of motion capture.
- **One command per step**, and a trained example.

> **Tested in simulation only.** Nothing here has run on a real K1 yet. Do not put a policy on the robot without your own safety checks, a
> gantry and an emergency stop.

## Quick start

Linux, an NVIDIA GPU (training uses about 18 GB; tested only on an RTX A6000 with 48 GB), [uv](https://docs.astral.sh/uv/), ffmpeg, a C compiler and the Python 3.12 headers.

```bash
git clone --depth 1 https://github.com/rllab-postech/MimicNow_k1.git && cd MimicNow_k1
tools/setup_env.sh          # Python environment
python3 k1.py setup         # K1 meshes for the videos
python3 k1.py check         # is everything there?
python3 k1.py demo          # plays the trained dances -> runs/k1_demo/dance1.mp4, dance2.mp4
```

Train the dances yourself (30 minutes): `python3 k1.py train dance`

The download is about 40 MB; without `--depth 1` about 350 MB more, the original's policies for the G1 in the history.

## Your own video

```bash
python3 k1.py setup --video                                             # once, about 16 GB, no account needed
python3 k1.py video clip.mp4 --name my_dance --start 5 --duration 30    # motion + preview video
python3 k1.py train my_dance                                            # 45 minutes: policy, score, video (--minutes 15 for a first look)
python3 k1.py train my_dance --continue                                 # optional, 25 minutes: train that policy further
python3 k1.py export my_dance                                           # files for the real robot, tested in MuJoCo
python3 k1.py deploy my_dance --host root@k1-SERIAL.local               # onto the robot; it does not move
```

**Look at the preview before training** (`data/k1_motions/my_dance/my_dance_preview.mp4`): a policy cannot be better than its motion. Best input:
a fixed camera, one person, the whole body always in view, a flat floor. Black bars, several people, jumps and other cases: [tools/video/README.md](tools/video/README.md).

| command | does | writes |
|---|---|---|
| `check` | checks GPU, environment and tools | |
| `setup [--video]` | downloads meshes, video tools | `third_party/`, `~/k1-motion` |
| `demo` | plays the released dance policy | `runs/k1_demo/` |
| `video CLIP --name NAME` | person video to K1 motion | `data/k1_motions/NAME/`, `configs/k1_NAME.yaml` |
| `mocap roll` | motion capture to K1 motion: run, dive roll, run | `data/k1_motions/roll/`, `configs/k1_roll.yaml` |
| `train NAME [--minutes M]` | trains a policy for the real robot, evaluates, records | `runs/k1_NAME/` |
| `train NAME --know-position` | the same, but the policy observes its position: simulation only | `runs/k1_NAME/` |
| `play NAME [--odometer]` | records the newest policy | `runs/k1_NAME/videos*/` |
| `export NAME` | files for the robot, MuJoCo test | `runs/k1_NAME/robot/` |
| `deploy NAME --host HOST [--check] [--remove]` | copies, installs, builds and checks them on the robot | the robot |
| `odometer NAME` | for a `--know-position` policy: trains the odometer, measures the drift | `runs/k1_NAME/odometer/` |

## The real robot

```bash
python3 k1.py train my_dance     # only inputs that the robot has: root_feedback is off (the two dances need no extra training)
python3 k1.py export my_dance    # policy.onnx, sim2real.yaml, motion .csv, config entries; then the MuJoCo test
python3 k1.py deploy my_dance --host root@k1-SERIAL.local    # exports first if needed; "local": the ai_sapiens container of this computer
```

`deploy` installs the policy, builds, and loads it with the robot's own program while its command output is off. It never starts or stops the robot's services, refuses
to work while the robot program runs, and puts the previous state back if anything fails. From a computer without this repository, copy `runs/k1_NAME/robot` there and run
`python3 deploy.py --host root@k1-SERIAL.local`.

ROBOTIS's robot software already reads BlinkMimic policies, and MimicNow's inputs have the same content, so the software needs no change. The
export is checked against the original policy, and the input also against ROBOTIS's own test vectors ([tests](#tests)); its complete ROS 2 stack (0.8.1: robot program,
controllers, safety controller, gantry, remote control messages) danced both dances in ROBOTIS's MuJoCo simulation, 8 of 8 runs without a fall, also on a slippery floor and with 10% more or less mass. It was not run on a real robot. A policy trained with
`--know-position` (`root_feedback: 0.3`) cannot be exported, with or without the odometer: the robot software has no place for a position. `video` and `train` made such policies by
default until 29 December 2026; `grep root_feedback runs/k1_NAME/args.json` shows 0.0, or nothing, for a policy that can be exported. Train the others again. Installation, checks and the order of tests on the gantry:
[docs/ROBOT_ko.md](docs/ROBOT_ko.md) (Korean).

Dance1 and Dance2 are also ready to install, without this repository, training or exporting: [Releases](https://github.com/rllab-postech/MimicNow_k1/releases).

## Results

One training run each on an RTX A6000, evaluated in simulation over the whole motion. No run fell.

| motion | training | score (1 is perfect) | body position error |
|---|---|---|---|
| Dance1 / Dance2 (6 s each) | 30 min | 0.979 / 0.983 | 2.0 / 1.9 cm |
| Gymnastics from a video (4 min 41 s) | 45 min | 0.961 | 3.3 cm |
| Group dance from a video (3 min 2 s) | 45 min | 0.950 | 3.8 cm |

The two motions from videos were trained with `--know-position`. **Policies for the real robot** do without it, and their motions keep to the speed limit and the
arm clearance:

| motion | score | body position error | MuJoCo test | ROBOTIS's complete robot stack, simulated | drift there |
|---|---|---|---|---|---|
| Dance1 / Dance2 | 0.979 / 0.983 | 2.0 / 1.9 cm | no fall | 8 of 8 runs finished | 2 to 8 cm |
| Gymnastics | 0.913 | 3.7 cm | no fall | 6 of 6 | 0.4 to 1.3 m |
| Group dance | 0.908 | 3.7 cm | no fall | 6 of 6 | 0.4 to 0.9 m |
| Taekwondo form (Taegeuk 1, 1 min 16 s) | 0.896 | 3.3 cm | no fall | 6 of 6 | 0.2 to 0.9 m |

- The arms never touch the body in the three long motions, and the gymnastics has all of its 32 hops.
- The group dance kneels in the original; here it is a lunge. It leaves out one full spin.
- In the kicks of the taekwondo form the ankle reaches 1.28 of 1.32 m. The robot shuffles its feet in two of the stances.
- Test the long motions on the gantry only after the short dances, with 2 m of free floor on every side.

**Run, dive roll, run** (7.5 s, from [motion capture](tools/mocap/README.md), simulation only): after 20 minutes of training 292 of 292 robots finished the MuJoCo test, with joints
5.4 degrees off. The first training fell apart after that, because its learning rate never came down; the setting that prevents it was then used for 35 minutes, on a K1 with a guard,
without a problem. The K1 hits the floor with 10 times its weight and more, **so this is not a motion for the real robot.**

**Compared with BlinkMimic**, one of the methods that ROBOTIS ships for the K1 in [cyclo_lab](https://github.com/ROBOTIS-GIT/cyclo_lab) (commit fa320af), after the same 30 minutes on the
same GPU and scored by one script:

| | body position error | feet | joint error (RMS) | feet sliding on the floor | score |
|---|---|---|---|---|---|
| Dance1: this project / BlinkMimic | 2.0 / 2.1 cm | 3.3 / 3.4 cm | 3.5 / **3.2** deg | **5** / 10 cm/s | 0.979 / 0.979 |
| Dance2: this project / BlinkMimic | 2.0 / 2.0 cm | 3.1 / **2.5** cm | 3.4 / **2.5** deg | **8** / 12 cm/s | 0.983 / **0.987** |

The two are about equally accurate: BlinkMimic follows the joints more closely, ours slides less. One run each, every policy in its own simulator; differences of a
few thousandths of the score or a millimetre mean nothing. Long motions from videos were not compared. ROBOTIS publishes no such numbers, so these are our own
measurements. They were measured before
the speed limit was added; the policy in `checkpoints/` has it (knees at 80% of their motors' limit instead of 99% in Dance1) and tracks its slightly slower motion as closely. Our first version, with the original's larger world model and without the foot contact reward, was slightly behind (0.970 / 0.985).

Distance from where the K1 should be at the end of the motion:

| how the policy knows its position | gymnastics | group dance |
|---|---|---|
| not at all: **default, as on the real robot** | 55 cm | 9 cm (42 on the way) |
| exact position | 3 cm | 2 cm |
| **odometer** | 3 cm | 8 cm |
| **odometer**, sensor noise | 13 cm | 12 cm |
| **odometer**, sensor noise, varied robot and floor (mean of 48 runs; worst) | 20 cm (76) | 18 cm (42) |

One run each, except for the last row. Without the position the drift is largely chance: earlier policies ended at 73 and 111 cm.

Known limits: the ankles track worst (5 to 7 cm). Hops reach about 40% of the person's height. The odometer was tested only on the two motions it
was trained on, and assumes a flat floor, a known start and an IMU heading without drift.
The source videos, their motions and their policies are not included, because the videos are not ours to share.

## How it works

1. **Motion** (`tools/video/`): GEM-X estimates the body motion, ROBOTIS's soma-retargeter fits it to the K1, `fit_arms.py` corrects the arms, and
   `measure_jumps.py` restores the hops. `tools/prepare_k1.py` writes the training data.
2. **Training** (`mimicnow/`, `scripts/train.py`): MimicNow learns a world model of the robot and trains the policy inside it.
3. **Position** (`mimicnow/odometer.py`): a small network estimates the K1's movement from the joint encoders, the IMU and the leg kinematics.

| where | what |
|---|---|
| `k1.py` | all commands |
| `mimicnow/` | training method, robots, odometer, robot inputs |
| `scripts/` | train, evaluate, record, export and test |
| `tools/`, `tools/video/`, `tools/mocap/` | environment, training data, motions from videos and motion capture ([overview](tools/README.md)) |
| `configs/`, `checkpoints/` | settings and released policies |
| `data/` | robot model, the two dances |
| `tests/` | [automatic tests](#tests) |
| `docs/` | [guide](docs/GUIDE_ko.md) and [real robot](docs/ROBOT_ko.md) in Korean, [changes to MimicNow](docs/CHANGES.md) |

`configs/mimicnow_k1.yaml` has all training settings. For the experiments of the paper (BONES-SEED, Unitree G1) use the [original](https://github.com/wangyenjen/MimicNow).

## Tests

```bash
.venv/bin/python -m pytest tests     # about a minute, no GPU
```

They export the released dance policy and check the network input against ROBOTIS's test vectors, a short MuJoCo test, installing and removing, what `deploy` does when
something fails, and the links and commands in the documents. GitHub runs them on every push. Training, videos and the real robot are not covered.

## Credits

This project is a fork of **[MimicNow](https://github.com/wangyenjen/MimicNow)** by Yen-Jen Wang, Shuying Deng, Haozhe Jiang, S. Shankar Sastry, Haozhi Qi and Pieter
Abbeel. The training method and most of the training code are theirs. If you use this repository in research, please cite their paper:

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

- **ROBOTIS**: the K1 model ([ai_sapiens](https://github.com/ROBOTIS-GIT/ai_sapiens)), motor constants, Dance1 and Dance2 ([cyclo_lab](https://github.com/ROBOTIS-GIT/cyclo_lab)), and
  [soma-retargeter](https://github.com/ROBOTIS-GIT/soma-retargeter). This is not an official ROBOTIS project.
- **NVIDIA**: [GEM-X](https://github.com/NVlabs/GEM-X) and [SOMA-X](https://github.com/NVlabs/SOMA-X), installed separately under their own licences.
- **Carnegie Mellon University**: the [motion capture library](http://mocap.cs.cmu.edu) behind the roll, created with funding from NSF EIA-0196217; BVH files by Bruce Hahne.
- **[XMimic](https://github.com/nico-bohlinger/xmimic)** by Nico Bohlinger: its notes gave the idea of the odometer. The implementation here is our own.
- **[BlinkMimic](https://github.com/fuyichen0725/blinkmimic)** and InstantTrack: the idea of the foot contact reward and the size of the world model for few motions.
- **[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)** by Chong Zhang (ETH Zurich, MIT License): parts of the simulation code, through MimicNow.
- The acknowledgements of the original authors are in [their README](https://github.com/wangyenjen/MimicNow#acknowledgements).

## License

[Apache License 2.0](LICENSE), as the original. The K1 model ([licence](data/k1_description/LICENSE)) and the dances ([licence](data/k1_dances/LICENSE)) are ROBOTIS's
under Apache 2.0. The files of MimicNow that we changed are listed in
[docs/CHANGES.md](docs/CHANGES.md); [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) have the notices of all code and data we use.
