"""The exported dance policy in MuJoCo, and that the test notices a fall."""

import json

from conftest import ROOT, run
import pytest

SCENE = "ai_sapiens/ai_sapiens_description/mujoco/k1_rev3/scene.xml"
pytestmark = pytest.mark.skipif(
    not any((p / SCENE).is_file() for p in (ROOT / "third_party", ROOT.parent / "cyclo_lab/third_party")),
    reason="needs ROBOTIS's K1 model: python k1.py setup",
)


def results(bundle, motion):
    return json.loads((bundle / f"test_{motion}.json").read_text())


def test_dances_finish(bundle):
    folder = bundle / "mimic/rllab_dance"
    out = run("scripts/test_robot_policy.py", folder, "--robots", 0.13, "--processes", 4)
    assert "All robots finished." in out
    first = {motion: results(bundle, motion) for motion in ("dance1", "dance2")}
    for rows in first.values():
        assert len(rows) == 11 and all(r["finished"] == r["robots"] and r["joint_error_deg"] < 6 for r in rows)
    run("scripts/test_robot_policy.py", folder, "--robots", 0.13, "--processes", 2)
    for motion, rows in first.items():  # the number of processes does not change the faults
        for a, b in zip(rows, results(bundle, motion), strict=True):
            assert a["robots"] == b["robots"] and a["joint_error_deg"] == pytest.approx(b["joint_error_deg"], abs=0.2)


def test_a_fall_is_noticed(bundle):
    params = bundle / "mimic/rllab_dance/params"
    (params / "dance2.csv").unlink()
    header, *rows = (params / "dance1.csv").read_text().splitlines()
    rows = [row.split(",") for row in rows]
    for t, row in enumerate(rows):  # a robot that sinks into the floor cannot be followed
        row[2] = str(float(row[2]) - 0.5 * t / len(rows))
    (params / "dance1.csv").write_text("\n".join([header, *map(",".join, rows)]) + "\n")
    out = run("scripts/test_robot_policy.py", bundle / "mimic/rllab_dance", "--robots", 0.01, "--processes", 4, code=2)
    assert "Not ready for the robot" in out
    assert all(r["finished"] == 0 and r["first_fall_s"] > 1 for r in results(bundle, "dance1"))
    assert "robots fell in the MuJoCo test of dance1" in run(bundle / "deploy.py", "--host", "local", code=1)
