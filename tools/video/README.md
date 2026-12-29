# Video of a person -> K1 motion

`python3 k1.py video clip.mp4 --name my_dance` runs `video_to_k1.py`, which calls the other tools in order. All its options work there too.

| step | tool | environment |
|---|---|---|
| body motion of one person | `gem_motion.py` (GEM-X 1.1) | GEM-X |
| joint frames, segments joined | `export_soma.py` | GEM-X |
| motion of the K1 | `retarget_k1.py` (soma-retargeter) | soma-retargeter |
| arms corrected | `fit_arms.py` | `.venv` |
| height of hops | `measure_jumps.py` | `.venv` |
| hands and forearms at least 2.5 cm from the trunk and the legs | `../clear_arms.py` (called by `prepare_k1.py`) | `.venv` |
| training data | `../prepare_k1.py` | `.venv` |
| the same motion as .npz and .csv of ROBOTIS's cyclo_lab (folder `robotis/`), for training with its own methods | `../motion_to_npz.py` | `.venv` |

Look at `data/k1_motions/my_dance/my_dance_preview.mp4` before training. Best input: a fixed camera, the whole body in view all
the time, one person (the largest one is taken), of any length: long
videos are extracted in overlapping segments. Cut black bars away with `--crop W:H:X:Y`. Steps on stairs, lying on the floor or holding objects are not modelled:
the ground is flat and the store contains the body only.

`retarget_k1.py` scales the person to a leg length at which the K1's knees bend like theirs; `measure_jumps.py` restores the height of hops
from the picture of a fixed camera, which the motion extraction flattens. `fit_arms.py` re-solves the arms after the retargeter, whose K1 profile keeps straight arms bent by 40-50 degrees; `--person X` picks the
person to follow, by default the tallest one.

Kneeling and squatting on the heels do not work on the K1: its knees would hit the floor. The tool prints a CAUTION when the pelvis gets that low; `--lowest 0.6` turns
such passages into a lunge on both feet. `--bridge 135.4:136.2` replaces a passage [s] that the extraction got wrong (somebody stands in front, a sudden spin) by a smooth
transition. Both options also work on a motion that exists: `MIMICNOW_ROBOT=k1 .venv/bin/python tools/prepare_k1.py --motions data/k1_motions/NAME --store data/k1_motions/NAME
--taxonomy data/k1_motions/NAME/taxonomy.json --lowest 0.6`; a motion longer than 20 s needs the same once more with `--store data/k1_motions/NAME/train --taxonomy
configs/curricula/k1_NAME.json --split 12`.

For a dance without jumps use `--no-hops`: steps towards the camera can look like hops.

In a crowd, make a track first: `track_person.py` (GEM-X environment) follows one person by clothing colour through crossings; pass its
file with `--track`.

## Running without external position tracking

A policy trained with `root_feedback` (`python3 k1.py train NAME --know-position`; off by default, because the real robot's software has no position) observes its horizontal offset to the reference. `mimicnow/odometer.py` estimates it from the joint
encoders, the IMU and the leg kinematics. The policy itself is unchanged.

```bash
# 1. data (once per policy; repeat with --odometer first.pt so that the robot moves as the estimate makes it move)
.venv/bin/python scripts/train_odometer.py collect --checkpoint runs/RUN/final.pt --motion-dir data/k1_motions/NAME --output data.pt
# 2. train on the data of one or several policies
.venv/bin/python scripts/train_odometer.py fit --data data.pt --steps 9000 --output odometer.pt
# 3. drift over the whole motion with the exact position, without a position and with the odometer; video
.venv/bin/python scripts/evaluate_odometer.py --checkpoint runs/RUN/final.pt --motion-dir data/k1_motions/NAME --odometer odometer.pt --output result.json
.venv/bin/python scripts/record_video.py --checkpoint runs/RUN/final.pt --motion-dir data/k1_motions/NAME --odometer odometer.pt --jobs 5 --out-dir OUT
```

It assumes a flat floor, a robot placed on its start position, and an IMU whose heading does not drift (the policy observes its heading
relative to the reference anyway). Tested in simulation only.

## Installation

`python3 k1.py setup --video` (or `tools/video/setup.sh [DIRECTORY]`) installs everything into `~/k1-motion`; no account is needed. Commits, package versions and
checksums are pinned.

| part | source | licence |
|---|---|---|
| motion extraction | [NVlabs/GEM-X](https://github.com/NVlabs/GEM-X) at 4aef145 | Apache-2.0 |
| its weights | [nvidia/GEM-X](https://huggingface.co/nvidia/GEM-X) at b111f2d | NVIDIA Open Model License |
| person detector | YOLOX HumanArt from OpenMMLab | see [MMPose](https://github.com/open-mmlab/mmpose) |
| body model | [nvidia/SOMA-X](https://huggingface.co/nvidia/SOMA-X) v0.3.3 | Apache-2.0 |
| K1 retargeting | [ROBOTIS-GIT/soma-retargeter](https://github.com/ROBOTIS-GIT/soma-retargeter) at 8728323 | Apache-2.0 |

ROBOTIS's own GEM-X pipeline uses an older GEM-X, which needs the access-gated SAM 3D Body; GEM-X 1.1 does not. The rights to the video itself are the user's
responsibility.
