"""Tests for the distractor-near-the-exit experiment."""

import numpy as np
import pytest

from src.otc.exit_distractor import DISK, MIN_SEPARATION, make_scene, score_scene

SEEDS = range(94000, 94012)


@pytest.mark.parametrize("kind", ["standing", "emerging"])
def test_scene_geometry(kind):
    """The distractor stays apart from the target and is hidden only when it should be."""
    built = [b for a in (-60, 60) for s in SEEDS if (b := make_scene(kind, 6, a, s))]
    assert built
    for frames, path in built:
        target = np.array([f["target_pos"] for f in frames])
        assert np.linalg.norm(path - target, axis=1).min() >= MIN_SEPARATION
        visible = [int((f["grid"] == 15).sum()) for f in frames]
        if kind == "standing":
            assert min(visible) > 40
            assert path[0, 0] == frames[0]["occ_bounds"][1] + DISK + 1
        else:
            assert min(visible) == 0
            assert visible[-1] > 40


def test_update_order_decides_whether_a_standing_distractor_takes_the_label():
    """Same scenes, same radius: only the slot update order differs."""
    built = [b for a in (-60, 60) for s in SEEDS if (b := make_scene("standing", 6, a, s))]
    target_first = [score_scene(*b, 7.5, "target") for b in built]
    distractor_first = [score_scene(*b, 7.5, "distractor") for b in built]
    assert sum(r["captured"] for r in target_first) > len(built) / 2
    assert sum(r["captured"] for r in distractor_first) == 0
    assert {r["step"] for r in target_first if r["captured"]} == {"track"}
