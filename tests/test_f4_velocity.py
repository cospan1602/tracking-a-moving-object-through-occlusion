from itertools import product

import numpy as np
from scipy.ndimage import label

from src.otc.f4_velocity import DESIGN, scene, score


def test_velocity_render_controls():
    for args in product("xy", (6, 10), ("continue", "reverse"), (0, 1)):
        movies = [scene(*args, cue) for cue in ("valid", "swapped", "absent")]
        for i, frames in enumerate(zip(*movies, strict=True)):
            first, centers = frames[0]
            assert label(first)[1] == 2
            for grid, points in frames:
                np.testing.assert_array_equal(grid > 0, first > 0)
                np.testing.assert_array_equal(points, centers)
                if i != 3:
                    np.testing.assert_array_equal(grid, first)
            codes = [[g[y, x] for x, y in p] for g, p in frames]
            tags = [3, 2] if args[-1] else [2, 3]
            if i == 3:
                assert codes == [tags, tags[::-1], [1, 1]]
            else:
                assert codes == [tags if i < 2 else [1, 1]] * 3
        assert i == len(DESIGN["approach"]) + 2


def test_unresolved_does_not_count_as_retention():
    assert score(None, None) == "unresolved"
    assert score((1, 2), None) == "unresolved"
    assert score((1, 3), (1, 2)) == "unresolved"


def test_close_pass_reversal_and_gate_boundary():
    from src.otc.f4_velocity import trial

    for path, mode, gate in product(("continue", "reverse"), DESIGN["modes"], (11, 17)):
        if mode == "nearest" and gate == 17:
            continue
        for gap in (6, 10):
            args = ("x", gap, path, 0)
            rows = [
                list(trial(*args, c, mode, None if mode == "nearest" else gate))
                for c in ("valid", "swapped", "absent")
            ]
            for good, bad, absent in zip(*rows, strict=True):
                assert good["outcome"] == absent["outcome"] == bad["relative_to_flash"]
                if good["after"] == 0:
                    assert bad["outcome"] == "exchanged"
                    continue
                if path == "reverse" and gap == 10 and gate == 11 and mode == "binding":
                    assert good["outcome"] == bad["outcome"] == "unresolved"
                    if good["after"] == 1:
                        assert good["births"] == 2
                    continue
                correct = (
                    (mode == "binding" or gap == 10) if path == "continue" else mode != "binding"
                )
                assert good["outcome"] == ("correct" if correct else "exchanged")
                assert bad["outcome"] == ("exchanged" if correct else "correct")
