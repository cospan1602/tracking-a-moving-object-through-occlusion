"""Audit synthetic poster endpoints with an explicit ambiguous category.

Run python -m src.otc.contact_audit. Only the evaluator sees disk locations.
The tracker still receives the original grids, including all contact frames.
"""

import csv
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage

from scripts.poster_check import MODES, score
from src.otc.ablation import simulate_spatial_trial
from src.otc.joint_matching import MATCHERS, POSTER_CSV

OUT = Path("experiments/otc_contact_audit.csv")
RADIUS = 4


def shared_patch(frame, radius=RADIUS):
    """Do visible disk footprints intersect the same 4-connected foreground patch?"""
    grid = frame["grid"]
    if not frame["target_vis_pixels"]:
        return False
    labels, _ = ndimage.label(grid > 0)
    yy, xx = np.ogrid[: grid.shape[0], : grid.shape[1]]

    def patches(pos):
        x, y = pos
        pixels = labels[(xx - x) ** 2 + (yy - y) ** 2 <= radius**2]
        return set(pixels) - {0}

    target = patches(frame["target_pos"])
    return any(target & patches(pos) for pos in frame["distractor_pos"])


def audit(saved):
    angle, seed = int(saved["angle"]), int(saved["seed"])
    frames = simulate_spatial_trial(occ_width=12, radius=RADIUS, turn_deg=angle, seed=seed)
    contact = [shared_patch(f) for f in frames]
    if contact[0] or not frames[-1]["target_vis_pixels"]:
        raise ValueError(f"Unexpected start or hidden endpoint at {angle=} {seed=}")
    rows = []
    for mode in MODES:
        for matcher in MATCHERS:
            kept = score(frames, mode, matcher)
            if matcher == "greedy" and kept != int(saved[mode]):
                raise ValueError(f"Poster mismatch at {angle=} {seed=} {mode=}")
            rows.append(
                dict(
                    angle=angle,
                    seed=seed,
                    mode=mode,
                    matcher=matcher,
                    contact_frames=sum(contact),
                    raw_kept=kept,
                    outcome="ambiguous" if contact[-1] else ("kept" if kept else "lost"),
                )
            )
    return rows


def main():
    with POSTER_CSV.open() as file:
        scenes = [r for r in csv.DictReader(file) if r["eligible"] == "1"]
    with Pool(3) as pool:
        rows = [r for trial in pool.map(audit, scenes, chunksize=5) for r in trial]
    with OUT.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = defaultdict(Counter)
    for row in rows:
        counts[row["angle"], row["mode"], row["matcher"]][row["outcome"]] += 1
    print("angle mode matcher kept lost ambiguous")
    for key, count in counts.items():
        print(*key, count["kept"], count["lost"], count["ambiguous"])


if __name__ == "__main__":
    main()
