"""The scorer must identify contact with the target, independent of label ownership."""

import csv

import numpy as np
import pytest

from src.otc.contact_audit import audit, shared_patch
from src.otc.joint_matching import POSTER_CSV


def scene(target, others, wall=None):
    yy, xx = np.ogrid[:12, :20]
    grid = np.zeros((12, 20), int)
    for x, y in [*others, target]:
        grid[(xx - x) ** 2 + (yy - y) ** 2 <= 1] = 1
    if wall is not None:
        grid[:, wall] = -1
    return dict(grid=grid, target_pos=target, distractor_pos=others, target_vis_pixels=5)


@pytest.mark.parametrize(
    "others,expected",
    [
        ([(6, 4)], True),  # edge adjacency
        ([(5, 4)], True),  # overlap
        ([(3, 4)], True),  # complete superposition
        ([(6, 5)], False),  # diagonal only
        ([(10, 4), (13, 4)], False),  # only distractors touch
    ],
)
def test_target_component(others, expected):
    assert shared_patch(scene((3, 4), others), radius=1) is expected


def test_occluder_breaks_connection():
    assert not shared_patch(scene((3, 4), [(6, 4)], wall=5), radius=1)


@pytest.mark.parametrize(
    "angle,seed,expected",
    [
        (30, 91020, ["ambiguous", "ambiguous"]),
        (45, 91020, ["lost", "kept"]),
        (45, 91041, ["kept", "lost"]),
    ],
)
def test_only_contact_at_endpoint_overrides_raw_scores(angle, seed, expected):
    with POSTER_CSV.open() as file:
        saved = next(
            r for r in csv.DictReader(file) if int(r["angle"]) == angle and int(r["seed"]) == seed
        )
    rows = [r for r in audit(saved) if r["mode"] == "accretion"]
    assert all(r["contact_frames"] > 0 for r in rows)
    assert {r["raw_kept"] for r in rows} == {0, 1}
    assert [r["outcome"] for r in rows] == expected
