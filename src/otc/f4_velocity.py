"""Preplanned close pass and reversal. Run python -m src.otc.f4_velocity."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from src.otc.f4_memory import CueMemory
from src.otc.identity_pairs import labels

DESIGN = json.loads(Path("refine-logs/f4-velocity/design.json").read_text())
OUT = Path("experiments/otc_f4_velocity.csv")


def scene(axis, gap, path, polarity, cue):
    size = DESIGN["size"]
    y, x = np.ogrid[:size, :size]
    tags = (3, 2) if polarity else (2, 3)
    flash = {"valid": tags, "swapped": tags[::-1], "absent": (1, 1)}[cue]
    for i, u in enumerate(DESIGN["approach"] + DESIGN["outgoing"][path]):
        offset = np.array([u, gap // 2])
        if axis == "y":
            offset = offset[::-1]
        centers = np.array([size // 2 + offset, size // 2 - offset])
        codes = tags if i < 2 else flash if i == 3 else (1, 1)
        grid = np.zeros((size, size), dtype=int)
        for (cx, cy), code in zip(centers, codes, strict=True):
            grid[(x - cx) ** 2 + (y - cy) ** 2 <= DESIGN["radius"] ** 2] = code
        yield grid, centers


def score(pair, reference):
    if pair is None or reference is None:
        return "unresolved"
    if pair == reference:
        return "correct"
    return "exchanged" if pair == reference[::-1] else "unresolved"


def trial(axis, gap, path, polarity, cue, mode, gate):
    nearest = mode == "nearest"
    tracker = CueMemory("nearest" if nearest else "binding")
    if not nearest:
        tracker.motion.predict_live = mode == "binding"
        tracker.motion.max_speed = gate
    for i, (grid, centers) in enumerate(scene(axis, gap, path, polarity, cue)):
        before = tracker.motion.next_label
        observed = tracker.step(grid)
        pair = labels(observed, centers)
        if i == 0:
            initial = pair
            if initial is None:
                raise ValueError("Missing initial assignment")
        if i < 3:
            continue
        if i == 3:
            flash_pair = pair
        slots = observed if nearest else tracker.motion.slots
        states = [
            dict(
                id=s.label,
                xy=s.g_code.tolist(),
                alive=s.alive,
                tag=s.label if nearest else tracker.binding.get(s.label),
            )
            for s in slots
        ]
        yield dict(
            axis=axis,
            gap=gap,
            path=path,
            polarity=polarity,
            cue=cue,
            mode=mode,
            gate=gate,
            after=i - 3,
            outcome=score(pair, initial),
            relative_to_flash=score(pair, flash_pair),
            births="" if nearest else tracker.motion.next_label - before,
            tracks=json.dumps(states, separators=(",", ":")),
        )


def runs():
    d = DESIGN
    for gate in (d["live_gate"], d["wide_gate"]):
        for args in product(
            d["axes"], d["lane_gaps"], d["outgoing"], d["polarities"], d["flash"], d["modes"]
        ):
            if args[-1] == "nearest" and gate == d["wide_gate"]:
                continue
            yield from trial(*args, None if args[-1] == "nearest" else gate)


def main():
    rows = list(runs())
    if len(rows) != 960:
        raise ValueError("Incomplete design")
    with OUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
