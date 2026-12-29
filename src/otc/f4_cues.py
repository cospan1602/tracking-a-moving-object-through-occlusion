"""Counterbalanced visible tags. Run python -m src.otc.f4_cues."""

import csv
from itertools import product
from pathlib import Path

import numpy as np

from src.otc.ablation import ControlledTracker
from src.otc.identity_pairs import labels, movie

OUT = Path("experiments/otc_f4_cues.csv")
CONDITIONS = (("absent", 0), *product(("valid", "swapped"), (0, 1, 3)))
MODES = ("accretion", "appearance")


def marked_movie(axis, hold, reverse, polarity, cue, flash):
    """flash=0 means sustained condition. Frame 1 is the first separate frame."""
    if (cue, flash) not in CONDITIONS:
        raise ValueError("Unknown cue schedule")
    tags = (3, 2) if polarity else (2, 3)
    y, x = np.ogrid[:49, :49]
    for i, (grid, centers) in enumerate(movie(axis, 1, hold, False, reverse)):
        after = i - 4 - hold
        visible = after > 0 and cue != "absent" and flash in (0, after)
        if i < 5 or visible:
            codes = tags[::-1] if visible and cue == "swapped" else tags
            for (cx, cy), code in zip(centers, codes, strict=True):
                grid[(x - cx) ** 2 + (y - cy) ** 2 <= 4] = code
        yield grid, centers


def trial(axis, hold, reverse, polarity, cue, flash, mode):
    tracker = ControlledTracker(mode=mode, assignment="joint")
    frames = marked_movie(axis, hold, reverse, polarity, cue, flash)
    for i, (grid, centers) in enumerate(frames):
        slots = tracker.step(grid)
        current = labels(slots, centers)
        if i == 0:
            initial = current
            if initial is None:
                raise ValueError("Initial pair missing")
        after = i - 4 - hold
        if after <= 0:
            continue
        outcome = (
            "correct"
            if current == initial
            else ("exchanged" if current == initial[::-1] else "unresolved")
        )
        yield dict(
            axis=axis,
            hold=hold,
            reverse=int(reverse),
            polarity=int(polarity),
            cue=cue,
            flash=flash,
            mode=mode,
            after=after,
            outcome=outcome,
            object0_label="" if current is None else current[0],
            object1_label="" if current is None else current[1],
            alive_originals=sum(s.alive and s.label in initial for s in slots),
        )


def main():
    rows = [
        r
        for axis, hold, reverse, polarity, (cue, flash), mode in product(
            "xy", (1, 3, 7), (False, True), (False, True), CONDITIONS, MODES
        )
        for r in trial(axis, hold, reverse, polarity, cue, flash, mode)
    ]
    with OUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
