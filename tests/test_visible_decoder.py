"""Geometry and score invariants, no EEG inputs."""

import numpy as np

from src.visible_decoder import diagnostics, targets


def test_position_grid():
    np.testing.assert_allclose(
        targets(np.array([60, 70, 80, 90])), [[0, 1], [-1, 0], [0, -1], [1, 0]], atol=1e-12
    )


def test_reversing_time_negates_advantage():
    y = targets(np.array([[51, 60, 64], [90, 81, 77]]))
    signs = np.array([1, -1])
    a, null = diagnostics(y[:, 1:], y, signs, 1)
    b, _ = diagnostics(y[:, 2:0:-1], y, signs, 1)
    assert null.shape == (999, 3)
    assert a[1] > 0
    np.testing.assert_allclose(a[1], -b[1])


def test_fixed_prediction_has_no_order_advantage():
    y = targets(np.array([[51, 60, 64], [90, 81, 77], [65, 74, 78], [74, 65, 61]]))
    pred = np.repeat(y[:, :1], 2, axis=1)
    obs, null = diagnostics(pred, y, np.array([1, -1, 1, -1]), 7, 20)
    np.testing.assert_allclose(obs[1], 0, atol=1e-12)
    np.testing.assert_allclose(null[:, 1], 0, atol=1e-12)
