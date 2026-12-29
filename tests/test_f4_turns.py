import numpy as np
from scipy.ndimage import label

from src.otc.f4_turns import STEPS, forecast, frames, geometry


def test_preflight_separation():
    assert len(STEPS) == 12
    for gap in (6, 10, 14, 18):
        for dx, dy in STEPS:
            movie = list(frames(gap, dx, dy, "x"))
            p, q = [f[1] for f in movie[-2:]]
            path = np.linspace(p, q, 101)
            minimum = np.linalg.norm(path[:, 0] - path[:, 1], axis=1).min()
            assert np.isclose(minimum, geometry(gap, dx, dy))
            if minimum < 5:
                continue
            for i, (grid, centers) in enumerate(movie):
                assert label(grid)[1] == 2 and (grid > 0).sum() == 26
                assert [grid[y, x] for x, y in centers] == ([2, 3] if i in (0, 1, 3) else [1, 1])


def test_ninety_degree_forecast():
    assert forecast(6, 0, 10, "binding", 32) == "correct"
    assert forecast(6, 0, -10, "binding", 32) == "exchanged"
    assert forecast(10, 10, 0, "nearest", None) == "tie"


def test_forecast_and_tracker_agree_outside_ties():
    from src.otc.f4_turns import run

    rows = list(run())
    assert len(rows) == 420
    ties = [r for r in rows if r["predicted"] == "tie"]
    assert len(ties) == 12
    assert all(r["predicted"] == r["outcome"] for r in rows if r["predicted"] != "tie")
    assert all(r["outcome"] == "unresolved" for r in ties if r["mode"] == "nearest")
    assert all(
        r["births"] == 2 for r in rows if r["mode"] == "binding" and r["outcome"] == "unresolved"
    )
