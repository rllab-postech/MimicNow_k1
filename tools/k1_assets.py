"""The K1's description, collision pairs and USD from a checkout of ROBOTIS-GIT/ai_sapiens (tools/prepare_k1.py --ai-sapiens)."""

import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET


def write_description(mjcf, licence, out):
    """The MJCF without visual geometry, motors, sensors and keyframes, and the collision meshes it needs."""
    tree = ET.parse(mjcf)
    root = tree.getroot()
    for parent in list(root.iter()):
        for geom in parent.findall("geom"):
            if geom.get("class") == "visual":
                parent.remove(geom)
    for tag in ("actuator", "sensor", "keyframe"):  # the joint drives are mimicnow/robot.py's
        for item in root.findall(tag):
            root.remove(item)
    used = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
    asset, compiler = root.find("asset"), root.find("compiler")
    mesh_dir = (mjcf.parent / compiler.get("meshdir")).resolve()
    for folder in ("mjcf", "meshes"):  # the clearance networks next to them stay: tools/fit_leg_gap.py, fit_body_gaps.py
        shutil.rmtree(out / folder, ignore_errors=True)
    (out / "mjcf").mkdir(parents=True)
    for item in list(asset):
        if item.tag != "mesh" or item.get("name") not in used:
            asset.remove(item)
            continue
        target = out / "meshes" / item.get("file")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(mesh_dir / item.get("file"), target)
    compiler.set("meshdir", "../meshes")
    tree.write(out / "mjcf/k1.xml")
    shutil.copyfile(licence, out / "LICENSE")


def write_collision_pairs(xml, out):
    """Pairs of collidable bodies, except joint-connected ones (bodies without a joint count as their parent link)."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(xml))
    link = lambda b: int(m.body_weldid[b])  # noqa: E731
    bodies = sorted({int(m.geom_bodyid[g]) for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]})
    pairs = []
    for i, a in enumerate(bodies):
        for b in bodies[i + 1 :]:
            la, lb = link(a), link(b)
            if la == lb or link(m.body_parentid[la]) == lb or link(m.body_parentid[lb]) == la:
                continue
            pairs.append([m.body(a).name, m.body(b).name])
    out.write_text(json.dumps({"description": "Body pairs of the K1 Rev.3 the simulator lets collide", "pairs": pairs}, indent=1) + "\n")
    return len(pairs)


def write_usd(xml, out):
    from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg

    if out.exists():
        shutil.rmtree(out)
    converter = MjcfConverter(
        MjcfConverterCfg(asset_path=str(xml), usd_dir=str(out), self_collision=True, force_usd_conversion=True, robot_type="Humanoid")
    )
    return converter.usd_path


def prepare_assets(checkout, description, xml, usd, model=None):
    """Everything that is made once per robot; the paths are those of mimicnow/robot.py. ``model``: MJCF of a changed K1 with the same joints
    in <folder>/mujoco/<name>/, instead of a checkout of ai_sapiens. It keeps the clearance networks of the K1, which do not know new parts."""
    description, xml = Path(description), Path(xml)
    if model:
        model = Path(model).resolve()
        write_description(model, model.parents[2] / "LICENSE", description)
        for name in ("body_gap_net.pt", "leg_gap_net.pt"):
            shutil.copyfile(description.parent / "k1_description" / name, description / name)
    else:
        source = Path(checkout).resolve()
        write_description(source / "ai_sapiens_description/mujoco/k1_rev3/k1.xml", source / "LICENSE", description)
    print("collidable body pairs:", write_collision_pairs(xml, description / "collision_pairs.json"))
    written = Path(write_usd(xml, Path(usd).parents[1]))
    if written.resolve() != Path(usd).resolve():
        raise RuntimeError(f"USD written to {written}, expected {usd}")
    print("USD:", written)
