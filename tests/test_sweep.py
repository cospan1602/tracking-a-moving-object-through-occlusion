"""Tests for the matching radius x screen width sweep."""

import pytest

from scripts.poster_check import score
from src.otc.ablation import simulate_spatial_trial
from src.otc.sweep import classify, eligible, score_frames


@pytest.mark.parametrize(
    ("first", "after", "expected"),
    [
        (0, [0, 0, 0], "kept"),
        (0, [3, None, 0], "recovered"),
        (0, [0, 0, 3], "lost"),
        (0, [0, None], "lost"),
        (None, [0, 0], "lost"),
        (0, [], "lost"),
    ],
)
def test_classify(first, after, expected):
    assert classify(first, after) == expected


@pytest.mark.parametrize("angle", [0, 45, 60])
def test_final_label_agrees_with_poster_endpoint(angle):
    """At the poster's settings, the new score must reproduce its endpoint score."""
    for seed in range(91000, 91015):
        frames = simulate_spatial_trial(occ_width=12, turn_deg=angle, seed=seed)
        assert eligible(frames)
        result = score_frames(frames, 7.5)
        assert (result["outcome"] != "lost") == bool(score(frames, "accretion"))
        assert result["wrong"] + result["missing"] <= result["visible"]


def test_never_hidden_target_is_ineligible():
    assert not eligible(simulate_spatial_trial(occ_width=4, seed=92000))
