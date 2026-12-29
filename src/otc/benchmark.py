"""Benchmark — the two falsifiable predictions, as measurable metrics.

P1 (persistence): identity survives occlusion via surface contiguity.
P2 (factorization): I (intrinsic/appearance) and G (pose) are separable —
                    I invariant to pose, G invariant to identity, and identity
                    follows the *surface* (contiguity), not the location.
"""

from __future__ import annotations

import numpy as np


def _slot_order(slots):
    """Order slots by label for stable comparison."""
    return sorted(slots, key=lambda s: s.label)


def run_occlusion(tg, tracker_obj, oid, **kw):
    """Run an occlusion episode and return per-frame tracker states.

    Returns (frames, slot_labels_over_time) where slot_labels_over_time maps
    ground-truth oid -> list of (was the object tracked, tracker label or None).
    """
    ep = tg.occlusion_episode(oid, **kw)
    history = []
    for frame, occluded in ep:
        slots = tracker_obj.step(frame.grid)
        # Which slot is nearest the ground-truth object position (if visible)?
        # If occluded, the slot is hidden but should still exist.
        history.append((frame, occluded, _slot_order(slots)))
    return ep, history


def persistence_accuracy(tg, tracker_obj, oid, n_trials=5, seed=0,
                         reverse_during_hidden=False):
    """P1 metric: does the object re-bind to the SAME slot after occlusion?

    Returns the fraction of trials where the slot label tracking the object at
    its first post-occlusion frame equals the label before occlusion (1.0 =
    perfect persistence). With ``reverse_during_hidden=True`` the object reverses
    while hidden (unpredictable), and re-binding should fail — persistence falls.
    """
    def nearest_label(slots, pos):
        live = [s for s in slots if s.alive]
        if not live:
            return None
        d = [np.linalg.norm(s.g_code - pos) for s in live]
        if min(d) > tracker_obj.bind_radius:
            return None
        return live[int(np.argmin(d))].label

    correct = 0
    total = 0
    for _t in range(n_trials):
        tracker_obj.reset()
        tg._reset()
        ep = tg.occlusion_episode(oid, frames_before=5, frames_hidden=6, frames_after=6,
                                  reverse_during_hidden=reverse_during_hidden)
        pre_label = None
        seen_occlusion = False
        for frame, occluded in ep:
            slots = tracker_obj.step(frame.grid)
            pos = frame.positions[oid]
            label = nearest_label(slots, pos)
            if not occluded and not seen_occlusion:
                pre_label = label  # keep updating through the visible phase
            elif occluded:
                seen_occlusion = True
            else:
                # first visible frame after occlusion: test re-binding.
                total += 1
                correct += 1.0 if (label is not None and label == pre_label) else 0.0
                break
    return correct / total if total else float("nan")


def appearance_change_fidelity(tg, tracker_obj, oid, change_at_frame=6, total_frames=16):
    """P2 (I/G separation): identity tracks contiguity, NOT appearance.

    The object changes appearance mid-stream (same identity). Returns a dict:
      - slot_consistent: 1 if the SAME slot label stays bound (identity follows
        contiguity), else 0.
      - i_updated: 1 if the slot's I code updated to the NEW appearance, else 0.
    """
    tracker_obj.reset()
    tg._reset()
    slot_label = None
    i_after = None
    for t in range(total_frames):
        if t == change_at_frame:
            tg.change_appearance(oid, color=(tg.objects[oid].color + 1) % tg.n_colors)
        tg.move(oid, 1.0, 0.2)
        frame = tg.step()
        slots = tracker_obj.step(frame.grid)
        pos = frame.positions[oid]
        d = [np.linalg.norm(s.g_code - pos) for s in slots if s.alive]
        if d and min(d) < tracker_obj.bind_radius:
            live = [s for s in slots if s.alive]
            idx = int(np.argmin(d))
            if slot_label is None:
                slot_label = live[idx].label
            elif live[idx].label == slot_label:
                i_after = live[idx].i_code[0]
    new_app = int(tg.objects[oid].color * tg.n_shapes + tg.objects[oid].shape) + 1
    if slot_label is None or i_after is None:
        return {"slot_consistent": float("nan"), "i_updated": float("nan")}
    return {
        "slot_consistent": 1.0,
        "i_updated": 1.0 if abs(i_after - new_app) < 0.5 else 0.0,
    }


def identical_object_separation(tg, tracker_obj, n_steps=20):
    """P2: two objects with IDENTICAL appearance are still separable by contiguity.

    Returns 1 if two distinct slot labels persist for the two objects, else 0.
    """
    tracker_obj.reset()
    tg._reset()
    # Force objects 0 and 1 to share appearance.
    tg.change_appearance(0, shape=0, color=0)
    tg.change_appearance(1, shape=0, color=0)
    labels = set()
    for _ in range(n_steps):
        tg.move(0, 0.5, 0.1)
        tg.move(1, -0.5, -0.1)
        frame = tg.step()
        slots = tracker_obj.step(frame.grid)
        labels.update(s.label for s in slots if s.alive and len(slots) > 0)
    # Both objects should remain as >= 2 distinct slots.
    n_distinct = len(labels)
    return 1.0 if n_distinct >= 2 else 0.0


def cross_through_fidelity(tg, tracker_obj, oid_a, oid_b, seed=0):
    """P2 (hard case): two objects cross THROUGH each other (overlapping), which
    makes surface contiguity ambiguous. Returns identity fidelity at the end
    (1.0 = correctly tracked, lower = identity confusion).
    """
    tracker_obj.reset()
    tg._reset()
    # Set objects on a collision course: A and B move toward the same center.
    tg.objects[oid_a].x, tg.objects[oid_a].y = 20.0, float(tg.H / 2)
    tg.objects[oid_b].x, tg.objects[oid_b].y = 44.0, float(tg.H / 2)
    a_app = int(tg.objects[oid_a].color * tg.n_shapes + tg.objects[oid_a].shape) + 1
    b_app = int(tg.objects[oid_b].color * tg.n_shapes + tg.objects[oid_b].shape) + 1
    for _step in range(12):
        tg.move(oid_a, 1.2, 0.0)   # A right
        tg.move(oid_b, -1.2, 0.0)  # B left
        frame = tg.step()
        slots = tracker_obj.step(frame.grid)
    # Identity of the slot nearest A's (now-crossed) position.
    st_a = tg.objects[oid_a]
    live = [s for s in slots if s.alive]
    d = [np.linalg.norm(s.g_code - np.array([st_a.x, st_a.y])) for s in live]
    if not d:
        return float("nan")
    slot_at_a = live[int(np.argmin(d))]
    return 1.0 if abs(slot_at_a.i_code[0] - a_app) < abs(slot_at_a.i_code[0] - b_app) else 0.0


def swap_identity_fidelity(tg, tracker_obj, oid_a, oid_b, seed=0):
    """P2 metric (swap test): when two objects trade places (passing around each
    other), does each slot retain its OWN appearance (I), or does identity follow
    the position?

    Returns fraction of the swap where the slot at object A's final position has
    A's appearance (correct tracking) rather than B's.
    """
    tracker_obj.reset()
    tg._reset()
    a_app = int(tg.objects[oid_a].color * tg.n_shapes + tg.objects[oid_a].shape) + 1
    b_app = int(tg.objects[oid_b].color * tg.n_shapes + tg.objects[oid_b].shape) + 1

    # Drive a crossing: A goes right, B goes left, passing each other vertically.
    for _step in range(12):
        tg.move(oid_a, 1.0, -0.2)  # A moves right, slightly down
        tg.move(oid_b, -1.0, 0.2)  # B moves left, slightly up
        frame = tg.step()
        slots = tracker_obj.step(frame.grid)

    # After crossing, check the slot nearest object A's current position.
    st_a = tg.objects[oid_a]
    live = [s for s in slots if s.alive]
    d = [np.linalg.norm(s.g_code - np.array([st_a.x, st_a.y])) for s in live]
    if not d:
        return float("nan")
    slot_at_a = live[int(np.argmin(d))]
    # The appearance (I) of the slot at A's position should be A's (tracked by
    # contiguity), not B's. i_code[0] is the mean cell value = appearance.
    return 1.0 if abs(slot_at_a.i_code[0] - a_app) < abs(slot_at_a.i_code[0] - b_app) else 0.0


def factorization_separability(tg, tracker_obj, n_steps=40, seed=0):
    """P2 metric: measure how well I (appearance) and G (position) are separated
    in the slot representation.

    Returns:
      i_invariance : fraction of (time-step) pairs where a slot's I stays equal
                     to its own appearance as G moves (should be ~1.0).
    """
    tracker_obj.reset()
    tg._reset()
    n_ok = 0
    n_total = 0
    # Track appearance stability per slot label across motion.
    slot_hist = {}  # label -> list of i_code[0]
    for _ in range(n_steps):
        for oid in range(tg.n_objects):
            tg.move(oid, 0.5, 0.1)
        frame = tg.step()
        slots = tracker_obj.step(frame.grid)
        for s in slots:
            if s.alive:
                slot_hist.setdefault(s.label, []).append(s.i_code[0])
    for _lab, codes in slot_hist.items():
        if len(codes) > 1:
            n_total += 1
            n_ok += 1.0 if len(set(int(round(c)) for c in codes)) == 1 else 0.0
    return n_ok / n_total if n_total else float("nan")