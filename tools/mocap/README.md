# Motion capture -> K1 motion

For motions that no video shows well: rolling hides half of the body from every camera, markers do not. `python3 k1.py mocap roll` makes a motion in which the K1
stands, runs, dives into a shoulder roll, gets up running and stops. No account and no video tools are needed; the K1 meshes are (`python3 k1.py setup`).

```bash
python3 k1.py mocap roll      # about a minute: data/k1_motions/roll, preview videos, configs/k1_roll.yaml
python3 k1.py train roll      # 45 minutes
python3 k1.py export roll     # files, MuJoCo test
.venv/bin/python scripts/measure_impacts.py runs/k1_roll/robot/mimic/rllab_roll    # how hard which link hits the floor
```

> **The roll is for the simulation.** The K1 hits the floor there with several times its weight, most of all with the pelvis and a hip motor. Do not try it on a robot.

| file | does |
|---|---|
| `recipes/roll.yaml` | which passages of which recordings, when the body is in the air and when it may touch the floor |
| `human.py` | reads the recordings and joins them where the strides are most alike |
| `fit_k1.py` | fits the K1 to the person over the whole motion at once |
| `mocap_to_k1.py` | all of it in one command, then `../prepare_k1.py` and the preview |

`fit_k1.py` does not only copy the pose. No part of the K1 goes through the floor, what touches the floor does not slide, the dive is a ballistic flight, joints keep to
78% of their motors' speed and the head stays off the floor. The K1's trunk cannot bend, so it rolls over hands, back and hip instead of a round back.

**Another motion** is another recipe. The library's [index](https://github.com/una-dinosauria/cmu-mocap/blob/HEAD/cmu-mocap-index-text.txt) lists 2,500 recordings. `passages` are
first and last frame at 50 Hz; `human.join` places and turns a recording, so only the stride has to match. `flight` and `rolling` are seconds in the joined motion. The motion
has to begin standing still: the fit takes the person's upright posture from there. Only the roll was tried.

**Few clips:** with one or two clips that stay hard, the training could not tell when to lower its learning rate, and the policy fell apart after 25 minutes. `k1.py train` now
sets `state_t1_max_s: 720` for such motions.

**Softer landings:** `reward_impact: 20` in the config makes it cost reward when pelvis, hips, trunk or head come down on the floor faster than 0.5 m/s. It is off by default.

**Late commands:** `command_delay_ms: 20` trains every robot with its own delay of 0 to 20 ms. A forward roll trained with it also stood 40 ms in MuJoCo; without it most robots fell at
30 ms. It is off by default.

**Continue instead of starting again:** `python3 k1.py train roll --continue` starts from the newest policy of the motion, `--continue FILE.pt` from any other one of the K1, with or
without added parts. The world model and the critic are not saved: they learn first (about four minutes), then the policy changes at a quarter of the usual rate. Two trainings with the
same settings can end differently well; going on from a good policy after a change of the config kept what it could do. Tried with a forward roll, twice 25 minutes.

**Habits of a policy** that the score hardly shows, each a line in the config and off by default:

| option | costs reward when | tried with |
|---|---|---|
| `reward_torque` | a command asks a motor for more than 90% of its torque limit | 4 |
| `reward_symmetry` | legs, waist or pelvis are not left-right symmetric where the reference is | 4 |
| `reward_impact_guard` | the surface of a guard (collision capsules and spheres named `guard_*`) comes down faster than 0.5 m/s. `reward_impact` sees only the robot behind it | 20 |
| `reward_impact_feet` | the soles come down faster than 1.2 m/s | 20 |
| `reward_impact_hands` | the hands come down faster than 0.8 m/s | 20 |

In the forward roll with a guard, the policy had twisted its legs by 40 degrees and always landed on one side. Continued with these three, 3 degrees and a load on both sides; the
shoulders were at their torque limit for 0 instead of 0.13 s (medians of 30 rolls in MuJoCo). The force of the whole landing did not fall: 3.7 instead of 3.4 times the weight.

**Tilted floors:** `floor_tilt: 6` gives every robot its own floor, tilted by up to 6 degrees in any direction; a fifth stay level. Off by default, at most 15.

**Into a motion out of running:** the robot's program can leave walking or running for a motion at any moment, in the middle of a step. With `entry_states: FILE.npz` a share
`entry_share` (0.5) of all training episodes starts like that, in clips whose name ends with `_entry`. The file holds states that your walking or running policy passes
through (format: `mimicnow/running_starts.py`); cut the `_entry` clip so that it begins at the speed the robot arrives with. Tried with a forward roll out of 1.0 to 2.5 m/s, K1 with a guard, in MuJoCo only.

**A K1 with added parts**, for example a guard: `MIMICNOW_ROBOT=k1_guard .venv/bin/python tools/prepare_k1.py --model DESCRIPTION/mujoco/NAME/k1.xml --motions ...`, where the MJCF
has the K1's joints. `--clear-floor` raises a motion where the new part would be in the floor; `test_robot_policy.py` and `measure_impacts.py` take the part's `scene.xml` as `--model`.
`measure_impacts.py --model A/scene.xml B/scene.xml` compares several, with a policy or with `--falls 400`; collision shapes named `guard_*` are listed apart from the bare link.

The data used in this project was obtained from [mocap.cs.cmu.edu](http://mocap.cs.cmu.edu). The database was created with funding from NSF EIA-0196217. CMU places no
restrictions on its use. The BVH conversion is by Bruce Hahne (cgspeed), downloaded from [una-dinosauria/cmu-mocap](https://github.com/una-dinosauria/cmu-mocap).
