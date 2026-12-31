"""Reading a motion store again (tools/prepare_k1.py): every clip must come back whole, not shifted into its neighbour."""

from argparse import Namespace
import sys

from conftest import ROOT, STUBS
import numpy as np
import pytest

sys.path[:0] = [*STUBS, str(ROOT / "tools")]

ORIGINAL, SLOWED = (120, 150), (121, 153)  # frames per clip before and after slowing down


def rows(lengths):
    """One value per clip and one per frame, to recognise every row."""
    return [np.stack((np.full(n, k), np.arange(n)), 1).astype(np.float32) for k, n in enumerate(lengths)]


def write(folder, split=0.0):
    from prepare_k1 import split_clips, write_store

    before = np.cumsum((0, *ORIGINAL))
    motions = [
        ({"name": n, "source": n, "source_sha256": "", "source_frames": 0, "first_row_before": int(b), "frames_before": f}, x)
        for n, b, f, x in zip("ab", before, ORIGINAL, rows(SLOWED), strict=False)
    ]
    write_store(folder, folder / "taxonomy.json", list(split_clips(motions, split)) if split else motions, {"speed_limit": 0.8})


def read(folder):
    from prepare_k1 import sources_of

    args = Namespace(bridge=None, lowest=None, clear_floor=False)
    return [x for _, x in sources_of([folder], args, None)]


def same(got, wanted):
    return len(got) == len(wanted) and all(np.array_equal(a, b) for a, b in zip(got, wanted, strict=True))


@pytest.mark.parametrize("originals", (True, False))
def test_read_store_again(tmp_path, originals):
    """The motions before the speed limit where they were kept, else the slowed ones."""
    write(tmp_path)
    if originals:
        np.save(tmp_path / "states_before_speed_limit.npy", np.concatenate(rows(ORIGINAL)))
    assert same(read(tmp_path), rows(ORIGINAL if originals else SLOWED))


@pytest.mark.parametrize("leftover", (True, False))
def test_read_split_store_again(tmp_path, leftover):
    """The parts, also where a file of an earlier, unsplit store was left in the folder."""
    if leftover:
        np.save(tmp_path / "states_before_speed_limit.npy", np.concatenate(rows(ORIGINAL)))
    write(tmp_path, split=3.0)
    clips = read(tmp_path)
    parts = np.load(tmp_path / "states.npy")
    assert len(clips) > 2 and same([np.concatenate(clips)], [parts])
