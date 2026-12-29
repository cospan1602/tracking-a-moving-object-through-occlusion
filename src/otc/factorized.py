"""Factorized (I, G) representation — the explicit slot code.

The object-tracking column factorizes each object into an intrinsic code I
(appearance: shape/color) and a pose code G (position). This module provides
the factorization machinery and the read-out probes used to test P2.

The factorization is *explicit* in the slot (I and G are separate fields), but
the scientific claim is about *separable read-out geometry*: a linear probe can
recover I independent of G, and G independent of I. The probes below make this
concrete.
"""

from __future__ import annotations

import numpy as np


def slot_vectors(slots):
    """Flatten the (I, G) codes of all slots into a population vector.

    Returns (X, n_slots), where X rows are slot vectors [I ... | G ...].
    """
    X = []
    for s in sorted(slots, key=lambda s: s.label):
        X.append(np.concatenate([np.asarray(s.i_code, float), np.asarray(s.g_code, float)]))
    return np.array(X)


def read_i(X, i_dim):
    """Identity read-out: the first i_dim entries of each slot vector."""
    return X[:, :i_dim]


def read_g(X, i_dim):
    """Pose read-out: the entries after the intrinsic code."""
    return X[:, i_dim:]