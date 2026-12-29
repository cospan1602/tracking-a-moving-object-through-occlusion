"""Run python -m src.otc.f4_turns predict, then python -m src.otc.f4_turns run."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

FORECAST = Path("refine-logs/f4-turns/predictions.csv")
OUT = Path("experiments/otc_f4_turns.csv")
STEPS = [(x, y) for x, y in product(range(-10, 11), repeat=2) if x * x + y * y == 100]
RULES = [("nearest", None)] + list(product(("binding", "binding_no_live"), (11, 32)))


def geometry(gap, dx, dy):
    x, y = -5, gap // 2
    t = min(1, max(0, -(x * dx + y * dy) / 100))
    separation = 2 * np.hypot(x + t * dx, y + t * dy)
    return float(separation)


def forecast(gap, dx, dy, mode, gate):
    h = gap // 2
    px = 5 if mode == "binding" else -5
    qx, qy = dx - 5, h + dy
    dot = px * qx + h * qy
    residual2 = min((px - qx) ** 2 + (h - qy) ** 2, (px + qx) ** 2 + (h + qy) ** 2)
    if gate is not None and residual2 > gate**2:
        return "unresolved"
    if dot == 0:
        return "tie"
    return "correct" if dot > 0 else "exchanged"


def predictions():
    for gap, (dx, dy) in product((6, 10, 14, 18), STEPS):
        distance = geometry(gap, dx, dy)
        for mode, gate in RULES:
            yield dict(
                gap=gap,
                dx=dx,
                dy=dy,
                mode=mode,
                gate=gate,
                min_distance=distance,
                predicted=forecast(gap, dx, dy, mode, gate) if distance >= 5 else "excluded",
            )


def frames(gap, dx, dy, axis):
    y, x = np.ogrid[:101, :101]
    for i, u in enumerate((-35, -25, -15, -5, -5 + dx)):
        offset = np.array([u, gap // 2 + (dy if i == 4 else 0)])
        if axis == "y":
            offset = offset[::-1]
        centers = np.array([50 + offset, 50 - offset])
        grid = np.zeros((101, 101), dtype=int)
        for j, (cx, cy) in enumerate(centers):
            grid[(x - cx) ** 2 + (y - cy) ** 2 <= 4] = j + 2 if i in (0, 1, 3) else 1
        yield grid, centers


def observe(gap, dx, dy, axis, mode, gate):
    from src.otc.f4_memory import CueMemory
    from src.otc.f4_velocity import score
    from src.otc.identity_pairs import labels

    tracker = CueMemory("nearest" if mode == "nearest" else "binding")
    if gate is not None:
        tracker.motion.predict_live = mode == "binding"
        tracker.motion.max_speed = gate
    for i, (grid, centers) in enumerate(frames(gap, dx, dy, axis)):
        before = tracker.motion.next_label
        pair = labels(tracker.step(grid), centers)
        if i == 0:
            initial = pair
        if i < 4 and pair != (2, 3):
            raise ValueError("Invalid approach")
    return score(pair, initial), tracker.motion.next_label - before if gate is not None else None


def run():
    with FORECAST.open() as stream:
        saved = list(csv.DictReader(stream))
    planned = list(predictions())
    if saved != [{k: "" if v is None else str(v) for k, v in r.items()} for r in planned]:
        raise ValueError("Prediction file differs from design")
    for r in planned:
        if r["predicted"] == "excluded":
            continue
        for axis in "xy":
            observed, births = observe(r["gap"], r["dx"], r["dy"], axis, r["mode"], r["gate"])
            yield dict(r, axis=axis, outcome=observed, births=births)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["predict", "run"])
    predict = parser.parse_args().stage == "predict"
    rows = list(predictions() if predict else run())
    with (FORECAST if predict else OUT).open("x" if predict else "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
