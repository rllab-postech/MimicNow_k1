# Third-party notices

The original MimicNow code is released under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE). MimicNow also
includes the third-party code and assets below, which remain under their original licenses.

## supermimic_vibed

- Project: supermimic_vibed, an open-source reproduction of SuperMimic
- Source: https://github.com/zita-ch/supermimic_vibed
- Copyright (c) 2026 ETH Zurich, Chong Zhang
- License: MIT (reproduced below)

Code reused or adapted from it:

- `mimicnow/rotations.py`: copied unchanged.
- `mimicnow/kinematics.py`, `mimicnow/robot.py`, `mimicnow/env.py` and `mimicnow/mdp.py`: adapted (the G1 forward
  kinematics, the robot and drive configuration, the simulation environment, and the observations, rewards and
  termination).
- `mimicnow/buffer.py` and `mimicnow/networks.py`: partly adapted (the replay buffer and parts of the actor and
  critic networks).
- `mimicnow/masked_reset.py`: the reset perturbations and the environment step, adapted from upstream `env.py`.
- `mimicnow/motion.py` and `tools/prepare_bones_seed.py`: small portions (the motion-library reference lookups and
  the finite-difference velocity estimates).
- `data/g1_description/g1_29dof.xml` and `data/g1_usd/`: generated from Unitree's URDF with the upstream conversion
  scripts `tools/urdf_to_mjcf.py` and `tools/mjcf_to_usd.py`.

MimicNow's original contributions include the world-model-guided curriculum, failure screening, reset strategies,
self-collision handling, and training optimizations.

```
MIT License

Copyright (c) 2026 ETH Zurich, Chong Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Unitree G1 model

- Project: unitree_ros, `robots/g1_description`
- Source: https://github.com/unitreerobotics/unitree_ros
- Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
- License: BSD 3-Clause, full text in [data/g1_description/LICENSE](data/g1_description/LICENSE) and
  [data/g1_usd/LICENSE](data/g1_usd/LICENSE)

Included: `data/g1_description/g1_29dof_rev_1_0.urdf` (the file at unitree_ros commit `adb48c7`, unchanged) and
`data/g1_description/meshes/` (unchanged); `data/g1_description/g1_29dof.xml` and `data/g1_usd/` are converted from
them (see above).

## Added in MimicNow_k1

The notices above are those of the original MimicNow at commit 9f7462d. In this repository the G1's part of `mimicnow/robot.py` is in `mimicnow/robot_g1.py`.
[docs/CHANGES.md](docs/CHANGES.md) lists every changed file. Added here:

- **ROBOTIS K1 model:** `data/k1_description/` and `data/k1_usd/`, converted from [ai_sapiens](https://github.com/ROBOTIS-GIT/ai_sapiens). Apache License 2.0
  ([licence](data/k1_description/LICENSE)).
- **Dance1 and Dance2:** `data/k1_dances/`, and the motor constants in `mimicnow/robot_k1.py`, from [cyclo_lab](https://github.com/ROBOTIS-GIT/cyclo_lab). Copyright 2026
  ROBOTIS CO., LTD. Apache License 2.0 ([licence](data/k1_dances/LICENSE)).
- **Test data:** `tests/data/`, from ROBOTIS's robot software; see [its README](tests/data/README.md).
