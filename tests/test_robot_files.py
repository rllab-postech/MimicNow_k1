"""The exported files: installing, removing, and what deploy.py does on the robot, with stand-ins for ROBOTIS's build and program."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

from conftest import run
import pytest
import yaml

DATA = Path(__file__).parent / "data"
NAME = "rllab_dance"


@pytest.fixture
def workspace(tmp_path):
    """A ROS workspace with as much of ai_sapiens as the tools look at."""
    package = tmp_path / "ws/src/ai_sapiens/ai_sapiens_sim2real"
    (package / "config").mkdir(parents=True)
    (package / "assets/k1/mimic").mkdir(parents=True)
    (package / "package.xml").write_text("<package><version>0.8.1</version></package>")
    (package / "config/k1_config.yaml").write_bytes((DATA / "k1_config.yaml").read_bytes())
    return SimpleNamespace(
        root=tmp_path / "ws", source=package.parent, config=package / "config/k1_config.yaml", assets=package / "assets/k1/mimic"
    )


def table(workspace):
    return yaml.safe_load(workspace.config.read_text())["selectors"]["mimic_selector"]["table"]


def test_install_and_remove(bundle, workspace):
    original = workspace.config.read_bytes()
    before = table(workspace)
    run(bundle / "install.py", workspace.source)
    after = table(workspace)
    ours = {code: state for code, state in after.items() if code not in before}
    assert before.items() <= after.items() and sorted(ours.values()) == ["MimicRllabDanceDance1", "MimicRllabDanceDance2"]
    config = yaml.safe_load(workspace.config.read_text())
    for state in ours.values():
        behavior = config["state_behaviors"][config["state_machine"]["states"][state]["run"]]
        assert (workspace.assets.parent / behavior["asset"] / "params" / behavior["motion"]).is_file()
    once = workspace.config.read_bytes()
    run(bundle / "install.py", workspace.source)
    assert workspace.config.read_bytes() == once, "installing twice changes nothing"
    run(bundle / "install.py", workspace.source, "--remove")
    assert workspace.config.read_bytes() == original and not (workspace.assets / NAME).exists()


def test_selector_in_use_gets_the_next_free_one(bundle, workspace):
    text = workspace.config.read_text()
    code = min(yaml.safe_load((bundle / f"{NAME}_config.yaml").read_text())["selectors"]["mimic_selector"]["table"])
    first = next(line for line in text.split("\n") if line.strip().startswith(f"{max(table(workspace))}:"))
    workspace.config.write_text(text.replace(first, f"{first}\n      {code}: {first.split(':')[1].strip()}"))
    before = table(workspace)
    run(bundle / "install.py", workspace.source)
    after = table(workspace)
    assert before.items() <= after.items() and len(after) == len(before) + 2


@pytest.fixture
def deploy(bundle, workspace, tmp_path, monkeypatch):
    """deploy.py's part on the robot. colcon always works; ros2 loads the policies, or not if the file `refuse` exists."""
    programs = tmp_path / "programs"
    programs.mkdir()
    loaded = "configuration, policy assets, and ONNX models are ready"
    scripts = dict(
        colcon="echo built >> $COLCON_WS/builds",
        ros2=f'case "$*" in *command_publisher_enabled:=false*) ;; *) echo moved > $COLCON_WS/moved;; esac\n'
        f"[ -e $COLCON_WS/refuse ] && {{ echo '[ERROR] bad policy'; exit 1; }}\necho '{loaded}'; exec sleep 60",
    )
    for name, text in scripts.items():
        (programs / name).write_text(f"#!/bin/bash\n{text}\n")
        (programs / name).chmod(0o755)
    (workspace.root / "install").mkdir()
    (workspace.root / "install/setup.bash").write_text("")
    monkeypatch.setenv("COLCON_WS", str(workspace.root))
    monkeypatch.setenv("PATH", f"{programs}{os.pathsep}{os.environ['PATH']}")
    spec = importlib.util.spec_from_file_location("deploy", bundle / "deploy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def robot(**options):
        r = module.Robot(SimpleNamespace(**{"names": [NAME], "check": False, "remove": False, **options}))
        r.setup, r.log = "true", tmp_path / "log"
        r.running = lambda: options.get("busy", [])
        return r

    return SimpleNamespace(module=module, robot=robot)


def test_deploy(deploy, workspace):
    original = workspace.config.read_bytes()
    deploy.robot(check=True).run()
    assert workspace.config.read_bytes() == original and not (workspace.root / "builds").exists()
    deploy.robot().run()
    assert (workspace.assets / NAME / "exported/policy.onnx").is_file() and len(table(workspace)) > 2
    deploy.robot(remove=True).run()
    assert workspace.config.read_bytes() == original and not (workspace.assets / NAME).exists()
    assert not (workspace.root / "moved").exists(), "the program ran with its command output on"


def test_deploy_puts_everything_back(deploy, workspace):
    original = workspace.config.read_bytes()
    (workspace.root / "refuse").touch()
    with pytest.raises(deploy.module.Failed, match="previous configuration"):
        deploy.robot().run()
    assert workspace.config.read_bytes() == original and not (workspace.assets / NAME).exists()
    assert (workspace.root / "builds").read_text().count("built") == 2, "the previous state is built again"


def test_deploy_leaves_a_running_robot_alone(deploy, workspace):
    original = workspace.config.read_bytes()
    with pytest.raises(deploy.module.Failed, match="is running"):
        deploy.robot(busy=["ai_sapiens_sim2real_node"]).run()
    assert workspace.config.read_bytes() == original


def test_deploy_wants_the_mujoco_test(bundle):
    out = run(bundle / "deploy.py", "--host", "local", code=1)
    assert "was not tested in MuJoCo" in out
    for motion, finished in (("dance1", 8), ("dance2", 7)):
        (bundle / f"test_{motion}.json").write_text(json.dumps([dict(case="nominal", robots=8, finished=finished)]))
    assert "1 robots fell in the MuJoCo test of dance2" in run(bundle / "deploy.py", "--host", "local", code=1)
