"""Deterministic F4 ablations. Run python -m src.otc.f4_mechanism."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from src.otc.ablation import ControlledTracker
from src.otc.identity_pairs import OUT as BASE
from src.otc.identity_pairs import labels, movie

OUT = Path("experiments/otc_f4_mechanism.csv")


class Probe(ControlledTracker):
    """Reverse solver inputs at selected frames without reordering persistent slots."""

    def __init__(self, live, area, gate=7.5):
        super().__init__(mode="velocity", assignment="joint", bind_radius=gate)
        self.predict_live = live
        self.use_accretion = area
        self.hits = [0, 0]
        self.flip_rows = self.flip_cols = False
        self.events = {}

    def _area_loss(self, slot, area, *, emerging):
        hit = super()._area_loss(slot, area, emerging=emerging)
        self.hits[int(emerging)] += int(hit)
        return hit

    def _components(self, grid):
        comps = super()._components(grid)
        return comps[::-1] if self.flip_cols else comps

    def step(self, grid):
        self.events.clear()
        return super().step(grid)

    def _assign(self, predictions, comps, used, gate):
        # ControlledTracker assigns live slots first, then hidden slots, even
        # when their distance gates coincide or one of the groups is empty.
        live = not self.events
        rev = self.flip_rows and live
        distances = [
            float(np.linalg.norm(p - c[0]))
            for p in predictions
            for j, c in enumerate(comps)
            if not used[j]
        ]
        matches = super()._assign(predictions[::-1] if rev else predictions, comps, used, gate)
        if rev:
            matches.reverse()
        self.events[live] = distances, [comps[j][0] for j in matches if j is not None]
        return matches


def run_one(axis, side, hold, lanes, live, area, rows=False, cols=False, gate=7.5):
    tracker = Probe(live, area, gate)
    split = 5 + hold
    info = dict(
        axis=axis,
        side=side,
        hold=hold,
        lanes=int(lanes),
        live=int(live),
        area=int(area),
        rows=int(rows),
        cols=int(cols),
        gate=gate,
    )
    history = []
    results = []
    for i, (grid, centers) in enumerate(movie(axis, side, hold, lanes, False)):
        tracker.flip_rows = rows and i == 5
        tracker.flip_cols = cols and i == split
        slots = tracker.step(grid)
        history.append(
            dict(
                frame=i,
                live_distances=tracker.events[True][0],
                hidden_distances=tracker.events[False][0],
                slots=[
                    dict(
                        label=s.label,
                        alive=s.alive,
                        hidden=s.hidden,
                        center=s.g_code.tolist(),
                        velocity=s.velocity.tolist(),
                        reference_area=s.ref_area,
                        appearance=s.i_code.tolist(),
                    )
                    for s in slots
                ],
            )
        )
        if i == 0:
            initial = labels(slots, centers)
            if initial is None:
                raise ValueError("No initial pair")
        if i == 5 and not lanes:
            d, _ = tracker.events[True]
            (survivor,) = [s.label for s in slots if s.alive]
            info.update(merge_tie=int(d[0] == d[1]), survivor=survivor)
        if i < split:
            continue
        if i == split and not lanes:
            d, selected = tracker.events[True]
            residual, rebound = tracker.events[False]
            info.update(
                split_tie=int(d[0] == d[1]),
                choice=selected[0][int(axis == "y")],
                residual=residual[0],
                rebound=int(bool(rebound)),
                births=len(slots) - 2,
            )
        current = labels(slots, centers)
        passed = int(current == initial)
        reversed_pair = int(labels(slots, centers[::-1]) == initial)
        if (lanes and not passed) or passed + reversed_pair > 1:
            raise ValueError(info)
        results.append(
            dict(
                info,
                after=i - split + 1,
                shrink=tracker.hits[0],
                emerge=tracker.hits[1],
                pass_correct=passed,
                reverse_correct="" if lanes else reversed_pair,
                prediction="pass" if passed else "reverse" if reversed_pair else "unresolved",
            )
        )
    return results, history


def main():
    with BASE.open() as stream:
        saved = {
            (
                r["axis"],
                int(r["side"]),
                int(r["hold"]),
                int(r["lanes"]),
                r["mode"],
                int(r["after"]),
            ): r
            for r in csv.DictReader(stream)
        }
    scenes = list(product("xy", (-1, 1), (1, 3, 7), (False, True)))
    for scene in scenes:
        for flag, mode in enumerate(("velocity", "accretion")):
            for r in run_one(*scene, flag, flag)[0]:
                old = saved[(*scene, mode, r["after"])]
                if any(
                    str(r[k]) != old[k] for k in ("pass_correct", "reverse_correct", "prediction")
                ):
                    raise ValueError("Baseline mismatch")
    results = []
    traces = []
    for gate in (7.5, 11.9, 12.0):
        for scene in scenes:
            if gate != 7.5 and (scene[2] != 3 or scene[3]):
                continue
            for rows, cols, live in product((False, True), repeat=3):
                off, a = run_one(*scene, live, False, rows, cols, gate)
                on, b = run_one(*scene, live, True, rows, cols, gate)
                for scores, frames in ((off, a), (on, b)):
                    settings = {
                        k: scores[0][k]
                        for k in (
                            "axis",
                            "side",
                            "hold",
                            "lanes",
                            "live",
                            "area",
                            "rows",
                            "cols",
                            "gate",
                        )
                    }
                    traces.append(dict(settings=settings, frames=frames))
                for r in off + on:
                    r["area_changed_state"] = int(a != b)
                    results.append(r)
    with OUT.with_suffix(".jsonl").open("w") as stream:
        for trace in traces:
            print(json.dumps(trace, allow_nan=False), file=stream)
    with OUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
