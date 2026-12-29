"""Deterministic identity counterfactuals. Run python -m src.otc.identity_pairs."""

import csv
from pathlib import Path

import numpy as np

from src.otc.ablation import ControlledTracker

OUT = Path("experiments/otc_identity_pairs.csv")


def movie(axis, side, hold, lanes, reverse):
    """Render two disks in identity order. Only the evaluator sees their centers."""
    if lanes and reverse:
        raise ValueError("Reversal would teleport between lanes")
    y, x = np.ogrid[:49, :49]
    for t in [*range(-5, 0), *([0] * hold), *range(1, 6)]:
        along = -abs(t) if reverse else t
        offset = np.array([side * 3 * along, 4 if lanes else 0])
        if axis == "y":
            offset = offset[::-1]
        centers = np.array([24 + offset, 24 - offset])
        grid = np.zeros((49, 49), dtype=int)
        for cx, cy in centers:
            grid[(x - cx) ** 2 + (y - cy) ** 2 <= 4] = 1
        yield grid, centers


def labels(slots, centers):
    """Require a unique visible label at each of two disjoint scoring gates."""
    pair = []
    for center in centers:
        hits = [s.label for s in slots if s.alive and np.linalg.norm(s.g_code - center) <= 2]
        if len(hits) != 1:
            return None
        pair.append(hits[0])
    return tuple(pair) if pair[0] != pair[1] else None


def trial(axis, side, hold, lanes, mode):
    frames = list(movie(axis, side, hold, lanes, False))
    if not lanes:
        alternate = list(movie(axis, side, hold, False, True))
        for (grid, _), (other, _) in zip(frames, alternate, strict=True):
            if grid.tobytes() != other.tobytes():
                raise ValueError("Counterfactual input differs")
    tracker = ControlledTracker(mode=mode, assignment="joint")
    initial = labels(tracker.step(frames[0][0]), frames[0][1])
    if initial is None:
        raise ValueError("Both disks must be identified at the start")
    for i, (grid, centers) in enumerate(frames[1:], 1):
        slots = tracker.step(grid)
        if i < 5 + hold:
            continue
        current = labels(slots, centers)
        prediction = (
            "pass"
            if current == initial
            else ("reverse" if current == initial[::-1] else "unresolved")
        )
        yield dict(
            axis=axis,
            side=side,
            hold=hold,
            lanes=int(lanes),
            mode=mode,
            after=i - 4 - hold,
            prediction=prediction,
            pass_correct=int(current == initial),
            reverse_correct="" if lanes else int(labels(slots, alternate[i][1]) == initial),
        )


def main():
    rows = [
        row
        for axis in ("x", "y")
        for side in (-1, 1)
        for hold in (1, 3, 7)
        for lanes in (True, False)
        for mode in ("contiguity", "velocity", "accretion")
        for row in trial(axis, side, hold, lanes, mode)
    ]
    with OUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
