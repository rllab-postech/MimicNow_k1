# Video of a person -> K1 motion

```bash
.venv/bin/python tools/video/video_to_k1.py clip.mp4 --name my_dance --start 0 --duration 10
.venv/bin/python scripts/train.py --config configs/k1_my_dance.yaml --run-dir runs/k1_my_dance --cache-dir runs/code_cache \
    --max-wall-seconds 900 --evaluate
.venv/bin/python scripts/record_video.py --checkpoint runs/k1_my_dance/final.pt --motion-dir data/k1_motions/my_dance \
    --source-video data/k1_motions/my_dance/source.mp4 --out-dir runs/k1_my_dance/videos
```

Look at `data/k1_motions/my_dance/my_dance_preview.mp4` before training. Best input: a fixed camera, the whole body in view all
the time, one person (the largest one is taken), of any length: long
videos are extracted in overlapping segments. Cut black bars away with `--crop W:H:X:Y`. Steps on stairs, lying on the floor or holding objects are not modelled:
the ground is flat and the store contains the body only.

`retarget_k1.py` scales the person to a leg length at which the K1's knees bend like theirs; `measure_jumps.py` restores the height of hops
from the picture of a fixed camera, which the motion extraction flattens. `fit_arms.py` re-solves the arms after the retargeter, whose K1 profile keeps straight arms bent by 40-50 degrees; `--person X` picks the
person to follow, by default the tallest one.

In a crowd, make a track first: `track_person.py` (GEM-X environment) follows one person by clothing colour through crossings; pass its
file with `--track`.

## Running without external position tracking

A policy trained with `root_feedback` observes its horizontal offset to the reference. `mimicnow/odometer.py` estimates it from the joint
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

## Installation (in `~/k1-motion`, no account needed)

| Part | Source | Environment |
|---|---|---|
| Motion extraction | NVlabs/GEM-X at 4aef145, `pip install -e '.[video,render]'`, PyTorch 2.11 cu130 | `GEM-X-nvlabs/.venv` |
| Weights (`GEM-X-nvlabs/weights`) | huggingface.co/nvidia/GEM-X at b111f2d; YOLOX HumanArt ONNX from OpenMMLab | |
| GPU person detection (optional, much faster) | `uv pip install --target ~/k1-motion/ort-gpu --no-deps onnxruntime-gpu==1.32.0` | `ort-gpu` |
| Body model (`GEM-X-nvlabs/assets/soma`) | huggingface.co/nvidia/SOMA-X v0.3.3 | |
| K1 retargeting | ROBOTIS-GIT/soma-retargeter, submodule of ROBOTIS-GIT/GEM-X at db94433 | `GEM-X/third_party/soma-retargeter/.venv` |

`fetch_lfs.py` replaces Git LFS pointer files where git-lfs is not installed. ROBOTIS's own GEM-X pipeline (an older GEM-X)
needs the access-gated SAM 3D Body; GEM-X 1.1 does not. Licences: GEM-X code Apache-2.0 and weights NVIDIA Open Model License; SOMA-X and
soma-retargeter Apache-2.0. The rights to the video itself are the user's responsibility.
