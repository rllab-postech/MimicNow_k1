"""Motion capture to K1: joining recordings, and the fit on a person who stands still (tools/mocap, without downloads)."""

import sys

from conftest import ROOT, STUBS, run
import numpy as np
import pytest

sys.path[:0] = [*STUBS, str(ROOT / "tools/mocap")]
from human import POINTS, compose, heading  # noqa: E402

BVH = """HIERARCHY
ROOT Hips
{
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
 JOINT Leg
 {
  OFFSET 0 -1 0
  CHANNELS 3 Zrotation Yrotation Xrotation
  End Site
  {
   OFFSET 0 -1 0
  }
 }
}
MOTION
Frames: 2
Frame Time: .0083333
0 0 0 0 0 0 0 0 0
0 5 0 0 0 0 90 0 0
"""


def person(frames):
    """Someone who stands upright and looks along x."""
    side = dict(UpLeg=(0, 0.1, 0.93), Leg=(0.02, 0.1, 0.5), Foot=(0, 0.1, 0.08), ToeBase=(0.12, 0.1, 0.03), ToeBase_end=(0.18, 0.1, 0.03))
    side |= dict(Arm=(0, 0.2, 1.4), ForeArm=(0, 0.22, 1.1), Hand=(0.05, 0.22, 0.85), HandIndex1=(0.06, 0.22, 0.75))
    places = dict(Hips=(0, 0, 1.0), Neck=(0, 0, 1.25), Head=(0, 0, 1.6))
    places |= {f"{s}{k}": (x, y * sign, z) for s, sign in (("Left", 1), ("Right", -1)) for k, (x, y, z) in side.items()}
    return np.tile(np.array([places[k] for k in POINTS], float), (frames, 1, 1))


def test_bvh(tmp_path):
    from human import joint_positions, read_bvh

    (tmp_path / "a.bvh").write_text(BVH)
    names, parents, offsets, channels, step, values = read_bvh(tmp_path / "a.bvh")
    assert names == ["Hips", "Leg", "Leg_end"] and parents == [-1, 0, 1] and step == pytest.approx(1 / 120, rel=1e-3)
    x = joint_positions(parents, offsets, channels, values)
    assert np.allclose(x[0], [[0, 0, 0], [0, -1, 0], [0, -2, 0]])
    assert np.allclose(x[1], [[0, 5, 0], [0, 4, 0], [1, 4, 0]])  # the knee turned by 90 degrees


def test_join():
    """Two walks in different directions become one straight walk without a jump."""
    forward = person(100) + np.arange(100)[:, None, None] * [0.02, 0, 0]
    sideways = (person(100) + np.arange(100)[:, None, None] * [0.02, 0, 0]) @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]]) + [5, 3, 0]
    x = compose([forward, sideways], [(10, 60), (20, 90)], 0)
    assert len(x) == 50 + 70 and abs(heading(x, 60)) < 1e-6
    assert np.allclose(np.diff(x[:, 0], axis=0), [0.02, 0, 0], atol=1e-9)


def test_fit(monkeypatch):
    monkeypatch.setenv("MIMICNOW_ROBOT", "k1")
    from fit_k1 import Body, Fit

    fit = Fit(person(60), Body(), (0.6, 0.6), (0.6, 0.6))
    before = sum(fit.costs(1.0)[0].values()).item()
    fit.solve(120)
    after = sum(fit.costs(1.0)[0].values()).item()
    rows, lines = fit.result()
    assert after < 0.1 * before and rows.shape == (60, 7 + 23) and np.isfinite(rows).all() and len(lines) == 3
    assert abs(rows[:, 2].mean() - 0.79) < 0.05  # the pelvis of a standing K1


def test_missing_guard_model():
    if not (ROOT / "data/k1_guard_description").exists():
        assert "prepare_k1.py --model" in run("-c", "import mimicnow.robot", code=1, MIMICNOW_ROBOT="k1_guard")


def test_model_files_keep_the_clearance_networks(tmp_path):
    """Making the K1's model again must not delete the networks, which take long to fit."""
    sys.path.insert(0, str(ROOT / "tools"))
    from k1_assets import write_description

    source = ROOT / "data/k1_description"
    (tmp_path / "leg_gap_net.pt").write_text("kept")
    for _ in range(2):
        write_description(source / "mjcf/k1.xml", source / "LICENSE", tmp_path)
    assert (tmp_path / "leg_gap_net.pt").read_text() == "kept"
    assert len(list((tmp_path / "meshes").rglob("*.stl"))) == len(list((source / "meshes").rglob("*.stl")))
