"""Checks for symmetric movies, ground truth and one-to-one scoring."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import label

from src.otc.identity_pairs import labels, movie, trial


@pytest.mark.parametrize("hold", [1, 3, 7])
def test_equal_inputs_opposite_identity(hold):
    for axis in ("x", "y"):
        for side in (-1, 1):
            a, b = [list(movie(axis, side, hold, False, rev)) for rev in (False, True)]
            assert len(a) == len(b) == hold + 10
            assert [label(g)[1] for g, _ in a] == [2] * 5 + [1] * hold + [2] * 5
            for i, ((g, p), (h, q)) in enumerate(zip(a, b, strict=True)):
                np.testing.assert_array_equal(g, h)
                np.testing.assert_array_equal(p, q if i < 5 + hold else q[::-1])
            np.testing.assert_array_equal(a[-1][1], a[0][1][::-1])


@pytest.mark.parametrize("mode", ["contiguity", "velocity", "accretion"])
def test_controls_and_paired_ceiling(mode):
    for hold in (1, 3, 7):
        for axis in ("x", "y"):
            for side in (-1, 1):
                control = list(trial(axis, side, hold, True, mode))
                assert all(r["pass_correct"] and r["reverse_correct"] == "" for r in control)
                paired = list(trial(axis, side, hold, False, mode))
                assert [r["after"] for r in paired] == [1, 2, 3, 4, 5]
                for r in paired:
                    assert r["pass_correct"] + r["reverse_correct"] == int(
                        r["prediction"] != "unresolved"
                    )


def test_gates_reject_hidden_missing_duplicate_and_extra_labels_in_gate():
    centers = np.array([[0, 0], [6, 0]])
    a, b = [SimpleNamespace(label=i, alive=True, g_code=p) for i, p in enumerate(centers)]
    assert labels([a, b], centers) == (0, 1)
    assert labels([a], centers) is None
    assert labels([a, a, b], centers) is None
    b.alive = False
    assert labels([a, b], centers) is None
    b.alive = True
    b.label = 0
    assert labels([a, b], centers) is None
