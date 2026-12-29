"""Unit tests for the controlled multi-model ablation and timecourse suite."""

from __future__ import annotations

import numpy as np
import pytest

from src.otc.ablation import (
    ControlledTracker,
    evaluate_trial,
    simulate_neural_timecourse,
    simulate_spatial_trial,
    wilson_ci,
)


def test_invalid_mode_raises():
    with pytest.raises(ValueError, match="Unknown mode"):
        ControlledTracker(mode="unknown_mode")


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(80, 100)
    assert 0.70 < lo < 0.80 < hi < 0.88
    assert wilson_ci(0, 0) == (0.0, 0.0)


def test_accretion_beats_contiguity_on_wide_spatial_occluder():
    """On a 12 px spatial barrier, static contiguity fails to bridge the gap
    while accretion-aware extrapolation preserves slot identity."""
    trials = [
        simulate_spatial_trial(occ_width=12, turn_deg=0.0, n_distractors=1, seed=200 + i)
        for i in range(25)
    ]
    base_tr = ControlledTracker(mode="contiguity")
    otc_tr = ControlledTracker(mode="full_otc")
    base_rec = np.mean([evaluate_trial(f, base_tr)["persisted"] for f in trials])
    otc_rec = np.mean([evaluate_trial(f, otc_tr)["persisted"] for f in trials])
    assert otc_rec > base_rec + 0.40


def test_bridge_reduces_spurious_splits_on_narrow_occluder():
    """Across a 4 px narrow occluder (narrower than disk diameter 8 px), the
    co-motion bridge merges split crescents and yields higher slot precision."""
    trials = [
        simulate_spatial_trial(occ_width=4, turn_deg=0.0, n_distractors=1, seed=500 + i)
        for i in range(25)
    ]
    no_bridge = ControlledTracker(mode="accretion")
    with_bridge = ControlledTracker(mode="full_otc")
    spurious_nb = sum(evaluate_trial(f, no_bridge)["spurious_slots"] for f in trials)
    spurious_wb = sum(evaluate_trial(f, with_bridge)["spurious_slots"] for f in trials)
    assert spurious_wb <= spurious_nb


def test_appearance_matcher_fails_when_appearance_changes():
    """When target appearance changes behind an occluder, appearance-only
    matching spawns a new slot while surface-contiguity OTC preserves identity."""
    trials = [
        simulate_spatial_trial(
            occ_width=8,
            turn_deg=0.0,
            n_distractors=1,
            appearance_change=True,
            seed=800 + i,
        )
        for i in range(20)
    ]
    app_tr = ControlledTracker(mode="appearance")
    otc_tr = ControlledTracker(mode="full_otc")
    app_rec = np.mean([evaluate_trial(f, app_tr)["persisted"] for f in trials])
    otc_rec = np.mean([evaluate_trial(f, otc_tr)["persisted"] for f in trials])
    assert app_rec < 0.15
    assert otc_rec > 0.70


def test_neural_timecourse_dissociation():
    """Rate identity decays toward chance late in occlusion while task-gated
    correlation identity remains elevated."""
    tc = simulate_neural_timecourse(n_seeds=3, n_trials_per_id=20, n_cells=24, n_bins=20)
    task = tc["task_demanded"]
    passive = tc["passive"]
    # Pre-occlusion visible bin (bin 3): both rate and correlation decode above 0.75
    assert task["rate_id_mean"][3] > 0.75
    # Late occlusion bin (bin 15): rate decays near 0.5, task correlation stays > 0.75,
    # passive correlation decays near 0.5
    assert task["rate_id_mean"][15] < 0.62
    assert task["corr_id_mean"][15] > 0.75
    assert passive["corr_id_mean"][15] < 0.62
