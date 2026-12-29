from itertools import product

import numpy as np
import pytest

from src.otc.f4_cues import CONDITIONS, marked_movie, trial
from src.otc.identity_pairs import movie


@pytest.mark.parametrize("hold", [1, 3, 7])
def test_pixels_and_ground_truth(hold):
    for axis, polarity, (cue, flash) in product("xy", (0, 1), CONDITIONS):
        opposite = {"absent": "absent", "valid": "swapped", "swapped": "valid"}[cue]
        a = marked_movie(axis, hold, False, polarity, cue, flash)
        b = marked_movie(axis, hold, True, polarity, opposite, flash)
        base = movie(axis, 1, hold, False, False)
        for i, ((grid, centers), (other, q), (mask, p)) in enumerate(zip(a, b, base, strict=True)):
            np.testing.assert_array_equal(grid, other)
            np.testing.assert_array_equal(grid > 0, mask > 0)
            np.testing.assert_array_equal(p, centers)
            np.testing.assert_array_equal(p, q if i < 5 + hold else q[::-1])
            after = i - 4 - hold
            tags = [3, 2] if polarity else [2, 3]
            if i >= 5:
                if after <= 0 or cue == "absent" or flash not in (0, after):
                    tags = [1, 1]
                elif cue == "swapped":
                    tags.reverse()
            assert [grid[y, x] for x, y in p] == tags


@pytest.mark.parametrize("mode", ["appearance", "accretion"])
def test_balanced_world_ceiling(mode):
    for axis, hold, polarity in product("xy", (1, 3, 7), (0, 1)):
        worlds = [trial(axis, hold, r, polarity, "absent", 0, mode) for r in (0, 1)]
        for a, b in zip(*worlds, strict=True):
            assert (a["outcome"], b["outcome"]) in {
                ("correct", "exchanged"),
                ("exchanged", "correct"),
                ("unresolved", "unresolved"),
            }


@pytest.mark.parametrize("flash", [0, 1, 3])
def test_motion_invariance_and_appearance_readout(flash):
    for axis, hold, reverse, polarity in product("xy", (1, 3, 7), (0, 1), (0, 1)):
        args = axis, hold, reverse, polarity
        neutral = list(trial(*args, "absent", 0, "accretion"))
        for cue, expected in (("valid", "correct"), ("swapped", "exchanged")):
            motion = trial(*args, cue, flash, "accretion")
            appearance = trial(*args, cue, flash, "appearance")
            for base, m, a in zip(neutral, motion, appearance, strict=True):
                for key in ("outcome", "object0_label", "object1_label", "alive_originals"):
                    assert m[key] == base[key]
                visible = flash in (0, a["after"])
                assert a["outcome"] == (expected if visible else "unresolved")
                assert a["alive_originals"] == (2 if visible else 0)
