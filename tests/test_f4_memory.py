from itertools import product

import numpy as np
import pytest
from scipy.ndimage import label

from src.otc.f4_memory import MODES, PATHS, scene, trial


@pytest.mark.parametrize("axis", ["x", "y"])
def test_arc_control(axis):
    for hold, rev, pol, cue in product((1, 3, 7), (0, 1), (0, 1), ("absent", "valid", "swapped")):
        a, b = [list(scene(axis, hold, rev, pol, cue, path)) for path in PATHS[1:]]
        assert len(a) == len(b) == 14 + hold
        for i, ((g, p), (h, q)) in enumerate(zip(a, b, strict=True)):
            if i < 11 + hold or i == 13 + hold:
                np.testing.assert_array_equal(g, h)
            else:
                assert not np.array_equal(g, h)
            if i >= 8 + hold:
                for grid, centers in [(g, p), (h, q)]:
                    assert label(grid)[1] == 2 and grid.max() == 1
                    assert all(grid[y, x] == 1 for x, y in centers)
        np.testing.assert_array_equal(a[-1][1], b[-1][1][::-1])


@pytest.mark.parametrize("mode", MODES)
def test_no_cue_world_pair(mode):
    for path in PATHS:
        a, b = [list(scene("x", 3, r, 0, "absent", path)) for r in (0, 1)]
        assert all(np.array_equal(g, h) for (g, _), (h, _) in zip(a, b, strict=True))
        x, y = [trial("x", 3, r, 0, "absent", path, mode) for r in (0, 1)]
        for u, v in zip(x, y, strict=True):
            assert (u["outcome"], v["outcome"]) in {
                ("correct", "exchanged"),
                ("exchanged", "correct"),
                ("unresolved", "unresolved"),
            }


@pytest.mark.parametrize("mode", ["nearest", "binding", "fixed"])
def test_neutral_endpoints_after_brief_cue(mode):
    for path, cue, reverse in product(PATHS, ("valid", "swapped"), (0, 1)):
        rows = list(trial("y", 7, reverse, 1, cue, path, mode))
        assert rows[2]["outcome"] == ("correct" if cue == "valid" else "exchanged")
        correct = (cue == "valid") != (mode == "fixed" and path == "continue")
        assert rows[-1]["outcome"] == ("correct" if correct else "exchanged")


@pytest.mark.parametrize("path", PATHS)
def test_swapped_reverse_and_valid_pass_have_identical_observations(path):
    a = scene("x", 1, 0, 1, "valid", path)
    b = scene("x", 1, 1, 1, "swapped", path)
    for i, ((g, p), (h, q)) in enumerate(zip(a, b, strict=True)):
        np.testing.assert_array_equal(g, h)
        np.testing.assert_array_equal(p, q if i < 6 else q[::-1])
