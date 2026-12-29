import numpy as np
import pytest

from src.otc.f4_mechanism import Probe, run_one


@pytest.mark.parametrize("area", [False, True])
def test_clipped_disk_activates_area_rules(area):
    tracker = Probe(True, area)
    y, x = np.ogrid[:25, :35]
    for t in range(6):
        cx = 6 + 2 * t
        grid = (((x - cx) ** 2 + (y - 12) ** 2) <= 4).astype(int)
        if t == 2:
            grid[:, cx + 1 :] = 0
        if t == 3:
            grid[:] = 0
        if t == 4:
            grid[:, :cx] = 0
        tracker.step(grid)
    assert tracker.hits == [int(area), int(area)]


@pytest.mark.parametrize(
    "live,area,rows,cols", [(0, 0, 0, 0), (1, 1, 1, 1), (1, 0, 0, 1), (0, 1, 1, 0)]
)
def test_smoke(live, area, rows, cols):
    for gate in (7.5, 11.9, 12):
        results, _ = run_one("x", 1, 3, False, live, area, rows, cols, gate)
        assert len(results) == 5
        assert results[0]["merge_tie"]
        assert results[0]["survivor"] == rows


@pytest.mark.parametrize("hold,default", [(1, "reverse"), (3, "unresolved"), (7, "unresolved")])
def test_contact_order_and_live_prediction(hold, default):
    for rows in (False, True):
        for cols in (False, True):
            for live in (False, True):
                args = ("y", -1, hold, False, live)
                off, a = run_one(*args, False, rows, cols)
                on, b = run_one(*args, True, rows, cols)
                assert a == b
                assert on[-1]["shrink"] == on[-1]["emerge"] == 0
                expected = "pass" if hold < 7 and (live or rows != cols) else default
                assert {r["prediction"] for r in off + on} == {expected}


def test_rebind_threshold():
    for gate, expected in [(11.9, "unresolved"), (12.0, "reverse")]:
        first = run_one("x", 1, 3, False, False, False, gate=gate)[0][0]
        assert first["residual"] == 12
        assert first["prediction"] == expected


def test_retained_distances_and_track_history():
    _, frames = run_one("x", 1, 3, False, False, False)
    assert len(frames) == 13
    assert frames[5]["live_distances"] == [3, 3]
    assert frames[8]["live_distances"] == [3, 3]
    assert frames[8]["hidden_distances"] == [12]
    assert len(frames[8]["slots"]) == 3


def test_equal_gates_do_not_conflate_live_and_hidden_assignments():
    scores, frames = run_one("x", 1, 3, False, False, False, gate=11)
    assert frames[8]["live_distances"] == [3, 3]
    assert frames[8]["hidden_distances"] == [12]
    assert scores[0]["prediction"] == "unresolved"
