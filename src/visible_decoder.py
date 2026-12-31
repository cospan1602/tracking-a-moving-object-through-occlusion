"""Circular ridge decoder and paired visible-trajectory diagnostics."""

import numpy as np


def predict(x, y, a):
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1e-8)
    z = (x - mu) / sd
    intercept = y.mean(0)
    beta = np.linalg.solve(z.T @ z + 0.1 * len(y) * np.eye(z.shape[1]), z.T @ (y - intercept))
    p = (a - mu) / sd @ beta + intercept
    return p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)


def targets(p):
    angle = (p - 50) * np.pi / 20
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1)


def contrasts(pred, y):
    """Mean cosine, correct minus swapped order, and correct minus start."""
    dots = (pred * y[:, 1:]).sum(-1)
    return np.array(
        [
            dots.mean(),
            (dots - (pred * y[:, 2:0:-1]).sum(-1)).mean(),
            (dots - (pred * y[:, :1]).sum(-1)).mean(),
        ]
    )


def diagnostics(pred, y, signs, seed, reps=999):
    """Shuffle complete trajectories within direction. Keep both times together."""
    if len(y) == 0 or pred.shape != (len(y), 2, 2) or y.shape != (len(y), 3, 2):
        raise ValueError("Expected two predictions and three positions per trial")
    if signs.shape != (len(y),) or not np.isin(signs, [-1, 1]).all():
        raise ValueError("Expected one direction per trial")
    order = np.tile(np.arange(len(y)), (reps, 1))
    rng = np.random.default_rng(seed)
    for sign in (-1, 1):
        ids = np.flatnonzero(signs == sign)
        order[:, ids] = rng.permuted(order[:, ids], axis=1)
    return contrasts(pred, y), np.array([contrasts(pred, y[idx]) for idx in order])
