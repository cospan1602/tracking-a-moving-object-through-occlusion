"""Brief cue memory under matched paths. Run python -m src.otc.f4_memory."""

import csv
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from src.otc.ablation import AblationSlot, ControlledTracker
from src.otc.f4_cues import OUT as BASE
from src.otc.f4_cues import marked_movie
from src.otc.identity_pairs import labels

OUT = Path("experiments/otc_f4_memory.csv")
MODES = ("accretion", "appearance", "fixed", "nearest", "binding")
PATHS = ("straight", "continue", "return")
ARC = ((9, 0), (8, 5), (5, 8), (0, 9), (-5, 8), (-8, 5), (-9, 0))


def scene(axis, hold, reverse, polarity, cue, path):
    frames = marked_movie(axis, hold, reverse, polarity, cue, 0 if cue == "absent" else 3)
    if path == "straight":
        yield from frames
        return
    for _ in range(8 + hold):
        yield next(frames)
    y, x = np.ogrid[:49, :49]
    for k in range(1, 7):
        offset = np.array(ARC[k if path == "continue" else min(k, 6 - k)])
        if axis == "y":
            offset = offset[::-1]
        centers = np.array([24 + offset, 24 - offset])
        grid = np.zeros((49, 49), dtype=int)
        for cx, cy in centers:
            grid[(x - cx) ** 2 + (y - cy) ** 2 <= 4] = 1
        yield grid, centers[::-1] if reverse else centers


class CueMemory:
    """Read distinct markings when visible. Transport their IDs by one of three rules."""

    def __init__(self, mode):
        self.mode = mode
        self.motion = ControlledTracker(mode="accretion", assignment="joint")
        self.binding = {}
        self.anchors = {}

    def step(self, grid):
        if self.mode == "binding":
            active = [s for s in self.motion.step(grid) if s.alive]
        else:
            active = [
                AblationSlot(j, np.array([app, area]), pos)
                for j, (pos, app, area) in enumerate(ControlledTracker._components(grid))
            ]
        if len(active) != 2:
            return []
        tags = [int(s.i_code[0]) for s in active]
        points = np.array([s.g_code for s in active])
        if len(set(tags)) == 2 and min(tags) > 1:
            self.binding = {s.label: t for s, t in zip(active, tags, strict=True)}
            self.anchors = dict(zip(tags, points, strict=True))
        if self.mode == "binding":
            if any(s.label not in self.binding for s in active):
                return []
            ids = [self.binding[s.label] for s in active]
        else:
            if len(self.anchors) != 2:
                return []
            ids = list(self.anchors)
            anchors = np.array(list(self.anchors.values()))
            costs = [np.linalg.norm(p - anchors, axis=1).sum() for p in (points, points[::-1])]
            if np.isclose(*costs):
                return []
            if costs[1] < costs[0]:
                ids.reverse()
            if self.mode == "nearest":
                self.anchors = dict(zip(ids, points, strict=True))
        return [replace(s, label=t) for s, t in zip(active, ids, strict=True)]


def trial(axis, hold, reverse, polarity, cue, path, mode):
    tracker = (
        ControlledTracker(mode=mode, assignment="joint")
        if mode in ("accretion", "appearance")
        else CueMemory(mode)
    )
    for i, (grid, centers) in enumerate(scene(axis, hold, reverse, polarity, cue, path)):
        pair = labels(tracker.step(grid), centers)
        if i == 0:
            if pair is None:
                raise ValueError("Initial labels missing")
            initial = pair
        after = i - 4 - hold
        if after > 0:
            outcome = (
                "correct"
                if pair == initial
                else "exchanged"
                if pair == initial[::-1]
                else "unresolved"
            )
            yield dict(
                axis=axis,
                hold=hold,
                reverse=int(reverse),
                polarity=int(polarity),
                cue=cue,
                path=path,
                mode=mode,
                after=after,
                outcome=outcome,
            )


def main():
    keys = ("axis", "hold", "reverse", "polarity", "cue", "mode", "after")

    def key(r):
        return tuple(str(r[k]) for k in keys)

    with BASE.open() as stream:
        old = {
            key(r): r["outcome"]
            for r in csv.DictReader(stream)
            if r["cue"] == "absent" or r["flash"] == "3"
        }
    rows = [
        r
        for args in product(
            "xy", (1, 3, 7), (0, 1), (0, 1), ("absent", "valid", "swapped"), PATHS, MODES
        )
        for r in trial(*args)
    ]
    replay = {
        key(r): r["outcome"]
        for r in rows
        if r["path"] == "straight" and r["mode"] in ("accretion", "appearance")
    }
    if old != replay or len(replay) != 720:
        raise ValueError("Prior cue outcomes changed")
    with OUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
