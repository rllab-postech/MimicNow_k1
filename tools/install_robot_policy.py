#!/usr/bin/env python3
"""Add the exported policies of this folder to a checkout of ROBOTIS-GIT/ai_sapiens. Run it where the source of the robot program is.

    python3 install.py /data/ai_sapiens              # everything in this folder, or name some: rllab_dance ...
    python3 install.py /data/ai_sapiens --remove

Copies mimic/<name> to ai_sapiens_sim2real/assets/k1/mimic/ and adds its motions to config/k1_config.yaml (a backup is kept). A selector code
that is already in use is replaced by the next free one. Needs Python with PyYAML only; it does not start or stop the robot program.
"""

import argparse
from pathlib import Path
import re
import shutil
import sys
import time

import yaml

HERE = Path(__file__).resolve().parent
SECTIONS = ((("selectors", "mimic_selector", "table"), 6), (("state_machine", "states"), 4), (("state_behaviors",), 2))


def look(node, keys):
    for k in keys:
        node = node[k]
    return node


def insert(text, keys, lines):
    """Put lines right below the header of a nested section, leaving everything else as it is."""
    out, depth = text.split("\n"), 0
    for i, line in enumerate(out):
        if re.match(rf"^{'  ' * depth}{re.escape(keys[depth])}:\s*(#.*)?$", line):
            depth += 1
            if depth == len(keys):
                return "\n".join(out[: i + 1] + lines + out[i + 1 :])
    sys.exit(f"Section {'.'.join(keys)} not found in the configuration")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="Folder of ai_sapiens")
    p.add_argument("names", nargs="*", help="Policies (default: all in this folder)")
    p.add_argument("--remove", action="store_true")
    args = p.parse_args()
    args.names = args.names or sorted(x.name for x in (HERE / "mimic").iterdir())
    package = Path(args.source) / "ai_sapiens_sim2real"
    path = package / "config/k1_config.yaml"
    if not path.is_file():
        p.error(f"{path} not found")
    before = text = path.read_text()
    for name in args.names:
        source = HERE / "mimic" / name
        if not source.is_dir():
            p.error(f"unknown policy {name}; available: {sorted(x.name for x in (HERE / 'mimic').iterdir())}")
        mark = f"  # {name}"
        text = "\n".join(line for line in text.split("\n") if not line.endswith(mark))  # an earlier installation
        if args.remove:
            continue
        new, config = yaml.safe_load((HERE / f"{name}_config.yaml").read_text()), yaml.safe_load(text)
        selectors, used, table = new["selectors"]["mimic_selector"], set(look(config, SECTIONS[0][0])), {}
        for code, state in sorted(selectors["table"].items()):
            code = next(c for c in range(code, 400) if c not in used)
            used.add(code)
            table[code] = state
        selectors["table"] = table
        for keys, indent in SECTIONS:
            entries, present = look(new, keys), look(config, keys)
            clash = [k for k in entries if k in present]
            if clash:
                sys.exit(f"{'.'.join(keys)} already has {clash}. Nothing was changed.")
            lines = []
            for key, value in entries.items():
                body = [f"{key}: {value}"] if not isinstance(value, dict) else [f"{key}:", *(f"  {a}: {b}" for a, b in value.items())]
                lines += [" " * indent + x + mark for x in body]
            text = insert(text, keys, lines)
        after = yaml.safe_load(text)
        if any(look(after, keys)[k] != v for keys, _ in SECTIONS for k, v in look(new, keys).items()):
            sys.exit("The configuration could not be extended. Nothing was changed.")
    if text != before:
        backup = path.with_name(f"k1_config.yaml.{time.strftime('%Y%m%d-%H%M%S')}.bak")
        shutil.copy2(path, backup)
        print("backup:", backup)
    for name in args.names:
        target = package / "assets/k1/mimic" / name
        if target.exists():
            shutil.rmtree(target)
        if not args.remove:
            shutil.copytree(HERE / "mimic" / name, target)
        print("removed" if args.remove else "installed", target)
    path.write_text(text)
    table = yaml.safe_load(text)["selectors"]["mimic_selector"]["table"]
    print("motions on the remote control:", *(f"  Mode {code - 200:02d} = {state}" for code, state in sorted(table.items())), sep="\n")


if __name__ == "__main__":
    main()
