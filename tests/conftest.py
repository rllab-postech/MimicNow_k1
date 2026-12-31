"""Tests of everything between a trained policy and the robot. They need no GPU:

.venv/bin/python -m pytest tests
"""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["MIMICNOW_ROBOT"] = "k1"  # read when mimicnow.robot is imported, by whichever test comes first
STUBS = [] if importlib.util.find_spec("isaaclab") else [str(ROOT / "tests/stubs")]


def run(*command, code=0, **env):
    """Run a program of the repository, expect its exit code, return its output."""
    env = {**os.environ, "MIMICNOW_ROBOT": "k1", "OMP_NUM_THREADS": "2", "PYTHONPATH": os.pathsep.join(STUBS), **env}
    p = subprocess.run([sys.executable, *map(str, command)], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.returncode == code, p.stdout[-4000:]
    return p.stdout


@pytest.fixture(scope="session")
def exported(tmp_path_factory):
    """The published dance policy, exported for the robot from the published motions."""
    folder = tmp_path_factory.mktemp("dance")
    motions = [ROOT / f"data/k1_dances/dance{i}.npz" for i in (1, 2)]
    run("tools/prepare_k1.py", "--motions", *motions, "--store", folder / "store", "--taxonomy", folder / "taxonomy.json")
    checkpoint = ROOT / "checkpoints/k1_dance.pt"
    options = "--checkpoint", checkpoint, "--motion-dir", folder / "store", "--name", "dance", "--out-dir", folder / "robot"
    out = run("scripts/export_robot_policy.py", *options)
    assert out.count("largest difference to the training side") == 2
    return folder / "robot"


@pytest.fixture
def bundle(exported, tmp_path):
    """A copy of the exported files that a test may change."""
    return Path(shutil.copytree(exported, tmp_path / "bundle"))
