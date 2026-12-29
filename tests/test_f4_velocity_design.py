"""Check the planned geometry independently of tracker outputs."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label


def test_velocity_design_separates_matching_rules_without_contact():
    design = json.loads(Path("refine-logs/f4-velocity/design.json").read_text())
    size, radius = design["size"], design["radius"]
    y, x = np.ogrid[:size, :size]
    approach = design["approach"]
    step = approach[-1] - approach[-2]
    assert np.all(np.diff(approach) == step)
    assert design["live_gate"] < 2 * step < design["wide_gate"]
    for gap in design["lane_gaps"]:
        for path, tail in design["outgoing"].items():
            positions = np.array([(u, gap / 2) for u in approach + tail])
            sign = 1 if path == "continue" else -1
            assert np.all(np.diff(positions[len(approach) - 1 :, 0]) == sign * step)
            for pos in positions:
                grid = np.zeros((size, size), dtype=bool)
                for cx, cy in (size // 2 + pos, size // 2 - pos):
                    grid |= (x - cx) ** 2 + (y - cy) ** 2 <= radius**2
                assert label(grid)[1] == 2
            last, first = positions[len(approach) - 1 : len(approach) + 1]
            predicted = last + [step, 0]
            nearest = np.linalg.norm(last - first) < np.linalg.norm(last + first)
            forward = np.linalg.norm(predicted - first) < np.linalg.norm(predicted + first)
            if path == "continue":
                assert forward and nearest == (gap == 10)
            else:
                assert nearest and not forward
