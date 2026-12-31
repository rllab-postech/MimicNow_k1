"""The documents: links to files exist, and the commands they show are commands of k1.py."""

import re

from conftest import ROOT, run
import pytest

DOCUMENTS = [
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    *(str(p.relative_to(ROOT)) for p in sorted((ROOT / "docs").glob("*.md"))),
    "tools/README.md",
    "tools/video/README.md",
    "tools/mocap/README.md",
]


@pytest.mark.parametrize("name", DOCUMENTS)
def test_links(name):
    text = (ROOT / name).read_text()
    for link in re.findall(r"\]\(([^)\s]+)\)|(?:src|href)=\"([^\"]+)\"", text):
        path = (link[0] or link[1]).split("#")[0]
        if path and "://" not in path and not path.startswith("mailto:"):
            assert ((ROOT / name).parent / path).exists(), f"{name}: {path}"


def test_commands():
    known = set(re.findall(r"^    (\w+) ", run("k1.py", "--help"), re.M))
    assert {"train", "export", "deploy"} <= known
    for name in DOCUMENTS:
        for command, rest in re.findall(r"python3? k1\.py (\w+)([^`\n#]*)", (ROOT / name).read_text()):
            assert command in known, f"{name}: k1.py {command}"
            options = set(re.findall(r"--[\w-]+", rest))
            if command != "video":  # its further options belong to tools/video/video_to_k1.py
                assert options <= set(re.findall(r"--[\w-]+", run("k1.py", command, "--help"))), f"{name}: k1.py {command}{rest}"
