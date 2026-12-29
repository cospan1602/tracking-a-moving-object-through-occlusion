"""Paired synthetic endpoint check. Run from the repository root as a module."""

import csv
from pathlib import Path

import numpy as np

from src.otc.ablation import ControlledTracker, simulate_spatial_trial

OUT = Path("results/odd-matter")
MODES = ("contiguity", "velocity", "accretion", "full_otc")
ANGLES = (0, 15, 30, 45, 60)


def label_at(slots, position):
    candidates = [(np.linalg.norm(s.g_code - position), s.label) for s in slots if s.alive]
    distance, label = min(candidates, default=(np.inf, None))
    return label if distance <= 7.5 else None


def score(frames, mode, assignment="greedy"):
    tracker = ControlledTracker(mode=mode, assignment=assignment)
    first = label_at(tracker.step(frames[0]["grid"]), frames[0]["target_pos"])
    for frame in frames[1:]:
        slots = tracker.step(frame["grid"])
    last = label_at(slots, frames[-1]["target_pos"])
    return int(first is not None and first == last)


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "paired.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["angle", "seed", "eligible", *MODES])
        for angle in ANGLES:
            for seed in range(91000, 91100):
                frames = simulate_spatial_trial(occ_width=12, turn_deg=angle, seed=seed)
                end = frames[-1]
                ok = (
                    min(f["target_vis_pixels"] for f in frames) == 0
                    and end["target_pos"][0] >= end["occ_bounds"][1] + 4
                )
                writer.writerow(
                    [angle, seed, int(ok), *[score(frames, m) if ok else "" for m in MODES]]
                )
            file.flush()


if __name__ == "__main__":
    run()
