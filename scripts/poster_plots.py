"""Rebuild color poster panels from paired synthetic endpoints."""

import matplotlib.pyplot as plt
import numpy as np

from scripts.poster_check import ANGLES, MODES, OUT
from src.otc.ablation import ControlledTracker, simulate_spatial_trial, wilson_ci

# One color per tracker in every figure. Turn angles use a separate light-to-dark ramp.
COLORS = {
    "contiguity": "#6a4ce2",
    "velocity": "#f47230",
    "accretion": "#257de0",
    "full_otc": "#00b894",
}
TURNS = [(0, "-", "#e58bb5"), (30, "--", "#c2407f"), (60, ":", "#7a1748")]
MARKERS = {"contiguity": "s-", "velocity": "o--", "accretion": "s-", "full_otc": "o--"}
SCREEN = "#e4e7ec"


def save(fig, stem):
    fig.savefig(OUT / (stem + ".pdf"), backend="pgf")
    fig.savefig(OUT / (stem + ".png"), dpi=300, backend="pgf")
    plt.close(fig)


def plot():
    rows = np.genfromtxt(OUT / "paired.csv", names=True, delimiter=",")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "font.family": "serif",
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}",
            "lines.linewidth": 1.8,
        }
    )
    groups = []
    for angle in ANGLES:
        sample = rows[rows["angle"] == angle]
        assert sorted(sample["seed"]) == list(range(91000, 91100))
        valid = sample[sample["eligible"] == 1]
        assert all(np.isin(valid[m], [0, 1]).all() for m in MODES)
        groups.append(valid)
        print(angle, len(valid), *[int(valid[m].sum()) for m in MODES])
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.95), layout="constrained", sharey=True)
    for ax, pair in zip(axes, [(0, 1), (2, 3)], strict=True):
        for j, index in enumerate(pair):
            m = MODES[index]
            y = np.array([g[m].mean() for g in groups])
            lo, hi = np.array([wilson_ci(g[m].sum(), len(g)) for g in groups]).T
            ax.errorbar(
                np.arange(5) + (-0.08 if j == 0 else 0.08),
                100 * y,
                yerr=100 * np.maximum(0, [y - lo, hi - y]),
                fmt=MARKERS[m],
                color=COLORS[m],
                mfc="white" if MARKERS[m] == "o--" else COLORS[m],
                capsize=3,
                label=["Position", "Velocity", "Edge rule", "Edge + bridge"][index],
            )
        ax.set(
            xticks=range(5),
            xticklabels=ANGLES,
            xlabel="Turn angle (degrees)",
            ylim=(-5, 105),
            yticks=range(0, 101, 25),
        )
        ax.grid(axis="y", color=".9")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=9)
    axes[0].set_ylabel(r"Original label recovered (\%)")
    save(fig, "recovery")
    fig, ax = plt.subplots(figsize=(3.525, 2.35), layout="constrained")
    ax.axvspan(58, 70, color=SCREEN, lw=0)
    for angle, style, color in TURNS:
        f = simulate_spatial_trial(seed=91000, turn_deg=angle)
        x, y = np.array([r["target_pos"] for r in f]).T
        ax.plot(x, y, style, color=color)
        ax.text(x[-1] + 1, y[-1], rf"${angle}^\circ$", va="center")
    ax.set(
        xlabel="Horizontal position (px)",
        ylabel="Vertical position (px)",
        xlim=(32, 108),
        ylim=(84, 41),
        aspect="equal",
    )
    save(fig, "paths")
    fig, ax = plt.subplots(figsize=(3.525, 2.55), layout="constrained")
    frames = simulate_spatial_trial(seed=91000)
    ax.axvspan(10.5, 14.5, color=SCREEN, lw=0)
    for mode, name in [("velocity", "Velocity"), ("accretion", "Edge rule")]:
        tracker = ControlledTracker(mode=mode)
        speeds = []
        for f in frames[:18]:
            slots = tracker.step(f["grid"])
            if not speeds:
                target = min(slots, key=lambda s: np.linalg.norm(s.g_code - f["target_pos"]))
            speeds.append(target.velocity[0])
        ax.plot(
            range(8, 18),
            speeds[8:],
            MARKERS[mode],
            color=COLORS[mode],
            mfc="white" if mode == "velocity" else COLORS[mode],
            markersize=4.5,
            label=name,
        )
    ax.set(xlabel="Frame", ylabel="Horizontal speed (px/frame)", ylim=(0, 2.1))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=9)
    save(fig, "speed")


if __name__ == "__main__":
    plot()
