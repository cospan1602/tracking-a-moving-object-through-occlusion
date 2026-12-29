"""Matching radius x screen width sweep with frame-by-frame label scoring.

Synthetic only. Each trial compares the target's label at frame 0 with its label
on every visible frame after the last fully hidden frame:

  kept      - the original label on every visible frame
  recovered - the original label at the end, with an earlier wrong or missing label
  lost      - a wrong or missing label on the final frame

The scoring radius stays at 7.5 px while the tracker's matching radius varies, so
a wider matching radius cannot pass simply by loosening the score.

Run from the repository root: python -m src.otc.sweep
"""

from __future__ import annotations

import csv
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.otc.ablation import ControlledTracker, simulate_spatial_trial, wilson_ci

OUT = Path("experiments/otc_radius_width.csv")
SCORE_RADIUS = 7.5
WIDTHS = (10, 12, 16, 20)
RADII = (3.5, 5.5, 7.5, 9.5, 11.5)
ANGLES = (0, 45, 60)
SEEDS = range(92000, 92100)
FIELDS = ("width", "angle", "seed", "radius", "outcome", "visible", "wrong", "missing")


def label_at(slots, position):
    near = [(float(np.linalg.norm(s.g_code - position)), s.label) for s in slots if s.alive]
    distance, label = min(near, default=(np.inf, None))
    return label if distance <= SCORE_RADIUS else None


def eligible(frames) -> bool:
    """The target vanished completely and cleared the far edge by the last frame."""
    end = frames[-1]
    return (
        min(f["target_vis_pixels"] for f in frames) == 0
        and end["target_pos"][0] >= end["occ_bounds"][1] + 4
    )


def classify(first, after) -> str:
    """Name the outcome from the starting label and the labels after reappearance."""
    if first is None or not after or after[-1] != first:
        return "lost"
    return "kept" if all(x == first for x in after) else "recovered"


def score_frames(frames, radius: float, mode: str = "accretion") -> dict:
    tracker = ControlledTracker(mode=mode, bind_radius=radius)
    labels = [label_at(tracker.step(f["grid"]), f["target_pos"]) for f in frames]
    hidden = [i for i, f in enumerate(frames) if f["target_vis_pixels"] == 0]
    after = [
        labels[i] for i in range(hidden[-1] + 1, len(frames)) if frames[i]["target_vis_pixels"] > 0
    ]
    missing = sum(x is None for x in after)
    return {
        "outcome": classify(labels[0], after),
        "visible": len(after),
        "wrong": sum(x is not None and x != labels[0] for x in after),
        "missing": missing,
    }


def run_scene(scene) -> list[dict]:
    width, angle, seed = scene
    frames = simulate_spatial_trial(occ_width=width, turn_deg=angle, seed=seed)
    base = {"width": width, "angle": angle, "seed": seed}
    if not eligible(frames):
        return [base | {"radius": r, "outcome": "ineligible"} for r in RADII]
    return [base | {"radius": r} | score_frames(frames, r) for r in RADII]


def main():
    scenes = [(w, a, s) for w in WIDTHS for a in ANGLES for s in SEEDS]
    with Pool(3) as pool:
        rows = [row for part in pool.map(run_scene, scenes, chunksize=20) for row in part]
    with OUT.open("w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print("width angle radius |   n kept recovered lost | final label 95% CI")
    for w in WIDTHS:
        for a in ANGLES:
            for r in RADII:
                c = Counter(
                    x["outcome"] for x in rows if (x["width"], x["angle"], x["radius"]) == (w, a, r)
                )
                n = len(SEEDS) - c["ineligible"]
                ok = c["kept"] + c["recovered"]
                lo, hi = wilson_ci(ok, n)
                print(
                    f"{w:5} {a:5} {r:6} | {n:3} {c['kept']:4} {c['recovered']:9} {c['lost']:4}"
                    f" | {ok}/{n} [{lo:.2f}, {hi:.2f}]"
                )


if __name__ == "__main__":
    main()
