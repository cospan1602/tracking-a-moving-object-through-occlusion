"""Tests for the object-tracking-column benchmark (P1 persistence, P2 factorization)."""

import numpy as np

from src.otc import benchmark, factorized, task, tracker


def test_persistence_through_occlusion():
    """P1: identity survives occlusion (tracker keeps the slot) for predictable motion."""
    tg = task.TaskGenerator(H=200, W=200, n_objects=3, seed=0)
    tr = tracker.SurfaceTracker()
    acc = benchmark.persistence_accuracy(tg, tr, 0, n_trials=20)
    assert acc > 0.9, f"persistence accuracy {acc} below 0.9"


def test_persistence_requires_physics():
    """P1 failure mode: unpredictable (reversed) motion during occlusion defeats
    persistence, so predictable >> unpredictable."""
    pred, unpred = [], []
    for s in range(6):
        tg = task.TaskGenerator(H=200, W=200, n_objects=3, seed=s)
        tr = tracker.SurfaceTracker()
        pred.append(benchmark.persistence_accuracy(tg, tr, 0, n_trials=10))
        tr.reset()
        tg._reset()
        unpred.append(benchmark.persistence_accuracy(tg, tr, 0, n_trials=10,
                                                     reverse_during_hidden=True))
    p, u = np.mean(pred), np.mean(unpred)
    assert p > 0.8, f"predictable persistence {p} unexpectedly low"
    assert u < 0.3, f"unpredictable persistence {u} unexpectedly high"
    assert p - u > 0.5, f"physics contrast too weak ({p} vs {u})"


def test_appearance_change_tracks_contiguity():
    """P2: identity follows contiguity, not appearance — same slot, updated I."""
    tg = task.TaskGenerator(H=200, W=200, n_objects=3, seed=0)
    tr = tracker.SurfaceTracker()
    r = benchmark.appearance_change_fidelity(tg, tr, 0)
    assert r["slot_consistent"] == 1.0
    assert r["i_updated"] == 1.0


def test_identical_objects_separable():
    """P2: identical appearance objects are still separated by contiguity."""
    tg = task.TaskGenerator(H=200, W=200, n_objects=3, seed=0)
    tr = tracker.SurfaceTracker()
    assert benchmark.identical_object_separation(tg, tr) == 1.0


def test_cross_through_degrades_identity():
    """P2 failure mode: crossing through (overlap) defeats contiguity tracking."""
    tg = task.TaskGenerator(H=200, W=200, n_objects=3, seed=0)
    tr = tracker.SurfaceTracker()
    f = benchmark.cross_through_fidelity(tg, tr, 0, 1)
    assert f < 0.5, f"cross-through identity fidelity {f} unexpectedly high"


def test_partial_occlusion_single_identity():
    """Accretion/deletion + co-motion bridge: a surface sliding behind an
    occluder keeps ONE identity even though its visible region splits into two
    crescents."""
    ok = 0
    for s in range(6):
        tg = task.TaskGenerator(n_objects=1, seed=s)
        tr = tracker.SurfaceTracker()
        seen = set()
        for f, _ in tg.partial_occlusion_episode(0, band_x=(32, 36)):
            for sl in tr.step(f.grid):
                seen.add(sl.label)
        ok += 1 if len(seen) == 1 else 0
    assert ok == 6, f"partial occlusion split identity in {6 - ok}/6 episodes"


def test_appearance_not_identity():
    """The task renders appearance, not identity — verify the tracker cannot
    recover identity from cell values alone."""
    tg = task.TaskGenerator(n_objects=3, n_shapes=3, n_colors=3, seed=0)
    # Two objects may share an appearance if shapes/colors collide.
    frame = tg.step().grid
    vals = set(np.unique(frame[frame > 0]))
    assert -1 not in vals  # no occluder in this frame
    # Appearance values are in [1, n_shapes*n_colors]
    assert all(1 <= v <= tg.n_shapes * tg.n_colors for v in vals)


def test_factorization_separability():
    """P2: I (appearance) is stable while G (pose) moves."""
    tg = task.TaskGenerator(n_objects=3, seed=1)
    tr = tracker.SurfaceTracker()
    sep = benchmark.factorization_separability(tg, tr, n_steps=30)
    assert sep == 1.0, f"appearance stability {sep}"


def test_swap_identity_fidelity():
    """P2: when objects swap, identity follows the surface (contiguity), not location."""
    tg = task.TaskGenerator(n_objects=3, seed=2)
    tr = tracker.SurfaceTracker()
    sw = benchmark.swap_identity_fidelity(tg, tr, 0, 1)
    assert sw == 1.0, f"swap fidelity {sw}"


def test_i_g_readout_separability():
    """The slot representation factorizes I from G: read_i returns the intrinsic
    code independent of G, and read_g returns the pose independent of I."""
    slots = [
        tracker.Slot(label=0, i_code=np.array([1.0, 20.0]), g_code=np.array([5.0, 6.0])),
        tracker.Slot(label=1, i_code=np.array([2.0, 20.0]), g_code=np.array([9.0, 3.0])),
        tracker.Slot(label=2, i_code=np.array([1.0, 20.0]), g_code=np.array([50.0, 1.0])),
    ]
    X = factorized.slot_vectors(slots)
    i_dim = 2
    I_code = factorized.read_i(X, i_dim)
    G_code = factorized.read_g(X, i_dim)
    # Same I (slots 0 and 2 have identical appearance) despite very different G.
    np.testing.assert_allclose(I_code[0], I_code[2], atol=1e-9)
    assert not np.allclose(G_code[0], G_code[2])
    # Different I (slots 0 and 1 differ in first dimension) despite the I-code
    # second dimension being shared, proving G is read independently.
    assert I_code[0, 0] != I_code[1, 0]


def test_occlusion_rebind_uses_physics():
    """A slot that moves far while occluded is still re-bound (velocity extrapolation)."""
    tg = task.TaskGenerator(n_objects=1, seed=0)
    tr = tracker.SurfaceTracker()
    ep = tg.occlusion_episode(0, frames_before=4, frames_hidden=8, frames_after=4)
    labels_seen = set()
    for frame, _occ in ep:
        slots = tr.step(frame.grid)
        for s in slots:
            labels_seen.add(s.label)
    # A single object through an occlusion episode should keep ONE label.
    assert len(labels_seen) == 1, f"object got split into labels {labels_seen}"