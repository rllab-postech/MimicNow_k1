#!/usr/bin/env python3
"""Replace Git LFS pointer files of a GitHub checkout by their contents (no git-lfs needed), checking size and SHA-256.
usage: fetch_lfs.py CHECKOUT OWNER/REPO [path prefix ...]"""

import hashlib
import pathlib
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

root, repo, prefixes = pathlib.Path(sys.argv[1]), sys.argv[2], tuple(sys.argv[3:]) or ("",)
git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, check=True).stdout  # noqa: E731
rev, jobs = git("rev-parse", "HEAD").strip(), []
for name in git("ls-files", "-z").split("\0"):
    p = root / name
    if (
        name
        and name.startswith(prefixes)
        and p.is_file()
        and p.stat().st_size < 300
        and p.read_bytes().startswith(b"version https://git-lfs")
    ):
        t = p.read_text()
        jobs.append((p, name, re.search(r"sha256:(\w+)", t)[1], int(re.search(r"size (\d+)", t)[1])))


def get(j):
    p, name, digest, size = j
    data = urllib.request.urlopen(f"https://media.githubusercontent.com/media/{repo}/{rev}/{urllib.parse.quote(name)}", timeout=300).read()
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"checksum mismatch: {name}")
    p.write_bytes(data)


print(len(jobs), "pointer files,", sum(j[3] for j in jobs) >> 20, "MiB")
with ThreadPoolExecutor(8) as pool:
    list(pool.map(get, jobs))
