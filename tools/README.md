# Data preparation

`python3 k1.py` runs most of these for you; their docstrings list all options.

| tool | does |
|---|---|
| `setup_env.sh` | installs the Python environment |
| `prepare_k1.py` | K1 motions (`.npz`, `.csv`) to the training store, clip taxonomy and K1 assets |
| `repair_motion.py`, `clear_arms.py` | the corrections `prepare_k1.py` makes: `--bridge`, `--lowest`, `--lift`, `--speed-limit`, `--clear-floor`; `--arm-gap` |
| `k1_motion.py`, `k1_assets.py` | parts of the above: motions as arrays; the K1 model from ROBOTIS's files (`--ai-sapiens`) |
| `motion_to_npz.py` | a motion as `.npz` and `.csv` for ROBOTIS's own training methods |
| `video/` | video of a person to K1 motion: [video/README.md](video/README.md) |
| `mocap/` | motion capture to K1 motion, a dive roll: [mocap/README.md](mocap/README.md) |
| `install_robot_policy.py` | copied into every robot export as `install.py`: [docs/ROBOT_ko.md](../docs/ROBOT_ko.md) |
| `deploy_robot_policy.py` | copied into every robot export as `deploy.py`: puts it on the robot (`k1.py deploy`) |
| `fit_leg_gap.py`, `fit_body_gaps.py` | refit the clearance networks of `data/k1_description`: [below](#robot-files-committed-under-data) |

The K1 files are formatted with `uvx ruff format` and checked with `uvx ruff check` ([ruff.toml](../ruff.toml)).

## Robot files (committed under `data/`)

| path | read by |
|---|---|
| `data/k1_usd/` (USD, MuJoCo physics variant) | simulator (`mimicnow/robot.py`) in training and evaluation |
| `data/k1_description/mjcf/k1.xml`, `meshes/` | forward kinematics and joint limits (`mimicnow/kinematics.py`), floor impacts (`mimicnow/impact.py`) |
| `data/k1_description/leg_gap_net.pt` | feasible start states (`mimicnow/start_state.py`), leg clearance cost (`mimicnow/self_collision.py`) |
| `data/k1_description/body_gap_net.pt` | clearance cost of the other body pairs (`mimicnow/self_collision.py`) |
| `data/k1_description/collision_pairs.json` | the body pairs the simulator lets collide (`tools/fit_body_gaps.py`) |

The clearance networks are small MLPs fitted to the smallest distance between the collision shapes of body pairs as a function of the joint angles. To refit them:

```bash
.venv/bin/python tools/fit_leg_gap.py   --motion-dir data/k1_motions/NAME --out runs/gap_nets/leg_gap_net.pt    # labels on the CPU (--workers, default 12)
.venv/bin/python tools/fit_body_gaps.py --motion-dir data/k1_motions/NAME --out runs/gap_nets/body_gap_net.pt   # labels on the CPU (default 22 workers), fit on the GPU if present
```

Copy a refitted file over the committed one to use it.
