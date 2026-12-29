"""Greedy versus joint matching on the exit-distractor scenes and the poster's scenes.

Synthetic only. Both matchers see identical frames. The greedy rows are also checked
against the saved results, so any change to the original tracker would stop the run.

Run from the repository root: python -m src.otc.joint_matching
"""

from __future__ import annotations

import csv
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from scripts.poster_check import MODES, score
from src.otc.ablation import simulate_spatial_trial
from src.otc.exit_distractor import OUT as EXIT_CSV
from src.otc.exit_distractor import make_scene, score_scene

OUT = Path("experiments/otc_joint_matching.csv")
POSTER_CSV = Path("results/odd-matter/paired.csv")
MATCHERS = ("greedy", "joint")
RADII = (3.5, 7.5, 11.5)
FIELDS = ("scenes", "condition", "angle", "seed", "matcher", "kept", "captured")


def exit_scene(key) -> list[dict]:
    (kind, gap, angle, seed), saved = key
    built = make_scene(kind, gap, angle, seed)
    rows = []
    for (first, radius), (outcome, captured) in saved.items():
        base = {"scenes": "exit", "angle": angle, "seed": seed}
        base["condition"] = f"{kind} gap={gap} first={first} radius={radius}"
        for m in MATCHERS:
            r = score_scene(*built, radius, first, m)
            if m == "greedy" and (r["outcome"], r["captured"]) != (outcome, captured):
                raise RuntimeError(f"greedy result changed: {base}")
            kept = int(r["outcome"] == "kept")
            rows.append(base | {"matcher": m, "kept": kept, "captured": r["captured"]})
    return rows


def poster_scene(saved) -> list[dict]:
    angle, seed = int(saved["angle"]), int(saved["seed"])
    frames = simulate_spatial_trial(occ_width=12, turn_deg=angle, seed=seed)
    rows = []
    for mode in MODES:
        for m in MATCHERS:
            kept = score(frames, mode, m)
            if m == "greedy" and kept != int(saved[mode]):
                raise RuntimeError(f"greedy result changed: {mode} {angle} {seed}")
            base = {"scenes": "poster", "condition": mode, "angle": angle, "seed": seed}
            rows.append(base | {"matcher": m, "kept": kept, "captured": ""})
    return rows


def main():
    exits = defaultdict(dict)
    with EXIT_CSV.open() as file:
        for x in csv.DictReader(file):
            if x["outcome"] != "ineligible" and float(x["radius"]) in RADII:
                key = (x["kind"], int(x["gap"]), int(x["angle"]), int(x["seed"]))
                setting = (x["first_slot"], float(x["radius"]))
                exits[key][setting] = (x["outcome"], int(x["captured"]))
    with POSTER_CSV.open() as file:
        posters = [x for x in csv.DictReader(file) if x["eligible"] == "1"]
    with Pool(3) as pool:
        rows = [r for part in pool.map(poster_scene, posters, chunksize=10) for r in part]
        rows += [r for part in pool.map(exit_scene, exits.items(), chunksize=10) for r in part]
    with OUT.open("w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    trials = defaultdict(dict)
    for r in rows:
        cell = (r["scenes"], r["condition"], abs(r["angle"]))
        trials[cell].setdefault((r["angle"], r["seed"]), {})[r["matcher"]] = r
    print("scenes condition |turn| | n | kept greedy>joint (gained, lost) | captured greedy>joint")
    for cell, pairs in trials.items():
        g = [p["greedy"] for p in pairs.values()]
        j = [p["joint"] for p in pairs.values()]
        gained = sum(b["kept"] > a["kept"] for a, b in zip(g, j, strict=True))
        lost = sum(b["kept"] < a["kept"] for a, b in zip(g, j, strict=True))
        line = f"{sum(a['kept'] for a in g)}>{sum(b['kept'] for b in j)} (+{gained}, -{lost})"
        if cell[0] == "exit":
            line += f" | {sum(a['captured'] for a in g)}>{sum(b['captured'] for b in j)}"
        print(*cell, "|", len(g), "|", line)


if __name__ == "__main__":
    main()
