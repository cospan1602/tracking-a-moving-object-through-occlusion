"""Does a larger matching radius put the target's label on a nearby distractor?

Synthetic only. The target turns while hidden, so it leaves the screen away from
its predicted exit. One distractor is placed near that predicted exit, on the side
the target turned away from. Each target path is reused in every condition:

  none     - no distractor
  standing - a still disk beside the exit, visible in every frame
  emerging - a disk that also goes behind the screen and leaves it near the exit

``gap`` is the vertical distance from the distractor to the predicted exit when the
unturned target would clear the screen. "captured" means the target's starting label
sits on the distractor in the final frame.

The tracker updates its slots one at a time, so an earlier slot picks a patch first.
``first_slot`` forces the target or the distractor to the front of that order.
``step`` records how a captured slot first reached the distractor: "rebind" from the
hidden state (limited by the matching radius) or "track" from the frame-to-frame
step (limited by max_speed, 11 px).

An exploratory run on seeds 93000-93099 left the order uncontrolled and suggested
this design. It also showed that a 2 px gap is nearly always ineligible at 45 degrees
and that 9.5 px behaves like 7.5 px, so both were dropped here.

Run from the repository root: python -m src.otc.exit_distractor
"""

from __future__ import annotations

import csv
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.otc.ablation import ControlledTracker, simulate_spatial_trial, wilson_ci
from src.otc.sweep import eligible, label_at

OUT = Path("experiments/otc_exit_distractor.csv")
HEIGHT, WIDTH, SCREEN = 160, 128, 12
DISK = 4
SPEED = 1.6
MIN_SEPARATION = 9.5  # closer disks can merge into one patch
RADII = (3.5, 5.5, 7.5, 11.5)
GAPS = (6, 10)
ANGLES = (-60, -45, 45, 60)
SEEDS = range(94000, 94060)
CONDITIONS = (("none", 0), *((k, g) for k in ("standing", "emerging") for g in GAPS))
FIELDS = ("kind", "gap", "angle", "seed", "first_slot", "radius", "outcome", "captured", "step")


def make_scene(kind: str, gap: float, angle: float, seed: int):
    """Return (frames, distractor path), or None when the scene breaks a rule."""
    args = {"H": HEIGHT, "W": WIDTH, "occ_width": SCREEN, "n_distractors": 0, "seed": seed}
    frames = simulate_spatial_trial(turn_deg=angle, **args)
    if not eligible(frames):
        return None
    if kind == "none":
        return frames, None
    straight = [f["target_pos"] for f in simulate_spatial_trial(**args)]
    edge = frames[0]["occ_bounds"][1]
    cross = next(i for i, p in enumerate(straight) if p[0] >= edge + DISK)
    side = np.sign(angle)
    at_exit = np.array([edge + DISK + 1.0, straight[cross][1] - side * gap])
    if kind == "standing":
        path = np.repeat(at_exit[None], len(frames), axis=0)
    else:
        velocity = SPEED * np.sqrt(0.5) * np.array([1.0, side])
        path = at_exit + (np.arange(len(frames)) - cross)[:, None] * velocity
    target = np.array([f["target_pos"] for f in frames])
    margin = DISK + 1
    if (
        path.min() < margin
        or path[:, 0].max() > WIDTH - margin
        or path[:, 1].max() > HEIGHT - margin
        or np.linalg.norm(path - target, axis=1).min() < MIN_SEPARATION
    ):
        return None
    yy, xx = np.ogrid[:HEIGHT, :WIDTH]
    painted = []
    for frame, (x, y) in zip(frames, path, strict=True):
        grid = frame["grid"].copy()
        grid[((xx - x) ** 2 + (yy - y) ** 2 <= DISK**2) & (grid == 0)] = 15
        painted.append(frame | {"grid": grid})
    return painted, path


def score_scene(
    frames, path, radius: float, first_slot: str = "target", assignment: str = "greedy"
) -> dict:
    tracker = ControlledTracker(mode="accretion", bind_radius=radius, assignment=assignment)
    first = label_at(tracker.step(frames[0]["grid"]), frames[0]["target_pos"])
    if first is None:
        return {"outcome": "lost", "captured": 0, "step": ""}
    slot = next(s for s in tracker.slots if s.label == first)
    tracker.slots.sort(key=lambda s: (s is slot) != (first_slot == "target"))
    step = ""
    for i, frame in enumerate(frames[1:], 1):
        was_alive = slot.alive
        tracker.step(frame["grid"])
        if path is not None and not step and slot.alive:
            if np.linalg.norm(slot.g_code - path[i]) < 2.5:
                step = "track" if was_alive else "rebind"
    kept = label_at(tracker.slots, frames[-1]["target_pos"]) == first
    captured = path is not None and label_at(tracker.slots, path[-1]) == first
    return {
        "outcome": "kept" if kept else "lost",
        "captured": int(captured),
        "step": step if captured else "",
    }


def run_scene(scene) -> list[dict]:
    kind, gap, angle, seed = scene
    base = {"kind": kind, "gap": gap, "angle": angle, "seed": seed}
    built = make_scene(kind, gap, angle, seed)
    orders = ("target",) if kind == "none" else ("target", "distractor")
    cells = [base | {"first_slot": o, "radius": r} for o in orders for r in RADII]
    if built is None:
        return [c | {"outcome": "ineligible"} for c in cells]
    return [c | score_scene(*built, c["radius"], c["first_slot"]) for c in cells]


def main():
    scenes = [(k, g, a, s) for k, g in CONDITIONS for a in ANGLES for s in SEEDS]
    with Pool(3) as pool:
        rows = [row for part in pool.map(run_scene, scenes, chunksize=20) for row in part]
    with OUT.open("w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    # Intervals treat trials as independent; +/- turns share a seed, so they run narrow.
    print("kind gap |turn| first radius | n kept captured | captured 95% CI | steps")
    cells = {}
    for x in rows:
        key = (x["kind"], x["gap"], abs(x["angle"]), x["first_slot"], x["radius"])
        cells.setdefault(key, []).append(x)
    for key, part in cells.items():
        part = [x for x in part if x["outcome"] != "ineligible"]
        n, hit = len(part), sum(x["captured"] for x in part)
        kept = sum(x["outcome"] == "kept" for x in part)
        lo, hi = wilson_ci(hit, n)
        steps = dict(Counter(x["step"] for x in part if x["step"]))
        print(*key, "|", n, kept, hit, f"| [{lo:.2f}, {hi:.2f}] |", steps)


if __name__ == "__main__":
    main()
