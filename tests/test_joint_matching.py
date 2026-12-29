"""Tests for the joint matching option in ControlledTracker."""

import numpy as np
import pytest

from scripts.poster_check import score
from src.otc.ablation import ControlledTracker, simulate_spatial_trial
from src.otc.exit_distractor import make_scene, score_scene


def comps(*xy):
    return [(np.array(p, dtype=float), 1.0, 49.0) for p in xy]


def test_unknown_assignment_is_rejected():
    with pytest.raises(ValueError, match="Unknown assignment"):
        ControlledTracker(assignment="nope")


def test_joint_does_not_let_the_first_slot_steal():
    """Slot 0 is nearest to slot 1's patch, and only slot 0 can reach the other one."""
    predictions = [np.array([0.0, 0.0]), np.array([4.0, 0.0])]
    patches = comps((4, 0), (-6, 0))
    greedy = ControlledTracker(assignment="greedy")._assign(predictions, patches, [False] * 2, 7)
    joint = ControlledTracker(assignment="joint")._assign(predictions, patches, [False] * 2, 7)
    assert greedy == [0, None]
    assert joint == [1, 0]


@pytest.mark.parametrize("assignment", ["greedy", "joint"])
def test_gate_and_used_patches_are_respected(assignment):
    tracker = ControlledTracker(assignment=assignment)
    used = [True, False]
    out = tracker._assign([np.zeros(2)], comps((1, 0), (9, 0)), used, 7.5)
    assert out == [None]
    assert used == [True, False]


def test_joint_result_does_not_depend_on_slot_order():
    built = [b for s in range(94000, 94010) if (b := make_scene("standing", 6, 60, s))]
    assert built
    for scene in built:
        a = score_scene(*scene, 7.5, "target", "joint")
        b = score_scene(*scene, 7.5, "distractor", "joint")
        assert a == b


@pytest.mark.parametrize("seed", [91020, 91041, 91063, 91084])
def test_poster_trials_joint_loses_end_with_touching_disks(seed):
    """At 30 degrees the matchers disagree only where two of three disks share a patch."""
    frames = simulate_spatial_trial(occ_width=12, turn_deg=30, seed=seed)
    assert (score(frames, "accretion", "greedy"), score(frames, "accretion", "joint")) == (1, 0)
    assert len(ControlledTracker._components(frames[-1]["grid"])) == 2
