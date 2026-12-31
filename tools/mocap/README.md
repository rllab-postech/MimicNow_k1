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

**A K1 with added parts**, for example a guard: `MIMICNOW_ROBOT=k1_guard .venv/bin/python tools/prepare_k1.py --model DESCRIPTION/mujoco/NAME/k1.xml --motions ...`, where the MJCF
has the K1's joints. `--clear-floor` raises a motion where the new part would be in the floor; `test_robot_policy.py` and `measure_impacts.py` take the part's `scene.xml` as `--model`.
`measure_impacts.py --model A/scene.xml B/scene.xml` compares several, with a policy or with `--falls 400`; collision shapes named `guard_*` are listed apart from the bare link.

The data used in this project was obtained from [mocap.cs.cmu.edu](http://mocap.cs.cmu.edu). The database was created with funding from NSF EIA-0196217. CMU places no
restrictions on its use. The BVH conversion is by Bruce Hahne (cgspeed), downloaded from [una-dinosauria/cmu-mocap](https://github.com/una-dinosauria/cmu-mocap).
