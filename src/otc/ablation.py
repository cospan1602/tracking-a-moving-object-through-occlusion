"""Controlled multi-model ablation and time-resolved neural readout suite.

Evaluates one mechanism change at a time on identical multi-object spatial
occlusion arenas, plus time-resolved rate vs. pairwise-correlation decoding:

  1. Contiguity only (baseline): nearest-neighbor spatial matching, static memory.
  2. + Velocity extrapolation: constant-velocity forward prediction while hidden.
  3. + Accretion propagation: freezes velocity and extrapolates inferred center
     when surface area shrinks at an occluder border (deletion).
  4. Full OTC (+ Co-motion bridge): merges split surface fragments across narrow
     occluders along the motion vector.
  5. Appearance-only baseline: binds by appearance similarity (shape/color)
     without topological contiguity or motion extrapolation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold


@dataclass
class AblationSlot:
    label: int
    i_code: np.ndarray
    g_code: np.ndarray  # inferred object center (x, y)
    alive: bool = True
    hidden: bool = False
    velocity: np.ndarray = None
    ref_area: float = 0.0  # unoccluded reference area


class ControlledTracker:
    """Configurable surface tracker for controlled one-change-at-a-time ablations."""

    def __init__(
        self,
        *,
        mode: str = "full_otc",
        bind_radius: float = 7.5,
        max_speed: float = 11.0,
        bridge_radius: float = 11.0,
        assignment: str = "greedy",
    ):
        valid = {"contiguity", "velocity", "accretion", "full_otc", "appearance"}
        if mode not in valid:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(valid)}")
        if assignment not in {"greedy", "joint"}:
            raise ValueError(f"Unknown assignment {assignment!r}; expected 'greedy' or 'joint'")
        self.assignment = assignment
        self.mode = mode
        self.use_velocity = mode in {"velocity", "accretion", "full_otc"}
        self.use_accretion = mode in {"accretion", "full_otc"}
        self.predict_live = self.use_accretion
        self.use_bridge = mode == "full_otc"
        self.bind_radius = bind_radius
        self.max_speed = max_speed
        self.bridge_radius = bridge_radius
        self.slots: list[AblationSlot] = []
        self.next_label = 0

    def reset(self):
        self.slots = []
        self.next_label = 0

    @staticmethod
    def _components(grid: np.ndarray):
        fg = grid > 0
        if not fg.any():
            return []
        lab, n = ndimage.label(fg)
        comps = []
        for idx in range(1, n + 1):
            mask = lab == idx
            ys, xs = np.where(mask)
            cent = np.array([float(xs.mean()), float(ys.mean())])
            # Majority pixel code inside the component = observed appearance
            vals = grid[mask]
            app = float(np.bincount(vals).argmax())
            area = float(mask.sum())
            comps.append((cent, app, area))
        return comps

    def _assign(self, predictions, comps, used, gate: float) -> list[int | None]:
        """Pick a component for each predicted position, no farther than ``gate``.

        "greedy" lets each slot take its nearest free component in slot order.
        "joint" makes as many matches as possible, then minimizes total distance,
        so slot order only matters for exact ties.
        """
        chosen: list[int | None] = [None] * len(predictions)
        free = [j for j in range(len(comps)) if not used[j]]
        if not predictions or not free:
            return chosen
        dist = np.array([[np.linalg.norm(comps[j][0] - p) for j in free] for p in predictions])
        if self.assignment == "joint":
            blocked = 1e6
            rows, cols = linear_sum_assignment(np.where(dist <= gate, dist, blocked))
            pairs = [(i, k) for i, k in zip(rows, cols, strict=True) if dist[i, k] <= gate]
        else:
            pairs = []
            for i in range(len(predictions)):
                k = int(np.argmin(dist[i]))
                if dist[i, k] <= gate:
                    pairs.append((i, k))
                    dist[:, k] = np.inf
        for i, k in pairs:
            chosen[i] = free[k]
            used[free[k]] = True
        return chosen

    def _area_loss(self, slot, area, *, emerging):
        threshold = 0.80 if emerging else 0.88
        return self.use_accretion and slot.ref_area > 0 and area < threshold * slot.ref_area

    def step(self, grid: np.ndarray) -> list[AblationSlot]:
        comps = self._components(grid)
        used = [False] * len(comps)

        if self.mode == "appearance":
            return self._step_appearance(comps, used)

        # 0. Extrapolate hidden slots if velocity prediction is enabled.
        if self.use_velocity:
            for s in self.slots:
                if s.hidden and s.velocity is not None:
                    s.g_code = s.g_code + s.velocity

        # 1. Match alive slots to visible components by spatial contiguity.
        alive = [s for s in self.slots if s.alive]
        expected = [
            s.g_code + s.velocity if self.predict_live and s.velocity is not None else s.g_code
            for s in alive
        ]
        matches = self._assign(expected, comps, used, self.max_speed)
        for s, best in zip(alive, matches, strict=True):
            if best is not None:
                cent, app, area = comps[best]
                # Check whether the surface is undergoing deletion at an occluder edge.
                occluding_now = self._area_loss(s, area, emerging=False)
                if occluding_now and s.velocity is not None:
                    # Propagate inferred center with frozen velocity instead of
                    # snapping to the receding visible crescent centroid.
                    s.g_code = s.g_code + s.velocity
                else:
                    new_vel = cent - s.g_code
                    # Smooth velocity slightly to resist pixel quantization jitter.
                    if s.velocity is None or np.linalg.norm(s.velocity) == 0:
                        s.velocity = new_vel
                    else:
                        s.velocity = 0.65 * new_vel + 0.35 * s.velocity
                    s.g_code = cent
                    s.ref_area = max(s.ref_area * 0.9, area)
                s.i_code = np.array([app, area])
                s.hidden = False
            else:
                s.alive = False
                s.hidden = True
                if self.use_velocity and s.velocity is not None:
                    s.g_code = s.g_code + s.velocity

        # 2. Re-bind hidden slots when a surface emerges near predicted g_code.
        hidden = [s for s in self.slots if s.hidden and not s.alive]
        matches = self._assign([s.g_code for s in hidden], comps, used, self.bind_radius)
        for s, best in zip(hidden, matches, strict=True):
            if best is not None:
                cent, app, area = comps[best]
                if not self._area_loss(s, area, emerging=True):
                    s.g_code = cent
                    s.ref_area = max(s.ref_area, area)
                else:
                    # Emerging sliver: blend predicted center toward emerging edge.
                    s.g_code = 0.5 * s.g_code + 0.5 * cent
                s.i_code = np.array([app, area])
                s.alive = True
                s.hidden = False

        # 2.5. Co-motion bridge: merge split crescent across a narrow occluder.
        if self.use_bridge:
            for s in self.slots:
                if not s.alive or s.velocity is None:
                    continue
                vnorm = float(np.linalg.norm(s.velocity))
                if vnorm < 0.2:
                    continue
                vhat = s.velocity / vnorm
                for j, (cent, app, area) in enumerate(comps):
                    if used[j]:
                        continue
                    delta = cent - s.g_code
                    dist = float(np.linalg.norm(delta))
                    # Must lie within bridge_radius and roughly along motion axis.
                    if 0 < dist <= self.bridge_radius and abs(float(vhat @ (delta / dist))) > 0.65:
                        used[j] = True
                        total_a = s.i_code[1] + area
                        s.g_code = (s.g_code * s.i_code[1] + cent * area) / max(total_a, 1.0)
                        s.i_code = np.array([app, total_a])
                        s.ref_area = max(s.ref_area, total_a)
                        break

        # 3. Spawn new slots for unmatched components.
        for j, (cent, app, area) in enumerate(comps):
            if not used[j]:
                self.slots.append(
                    AblationSlot(
                        label=self.next_label,
                        i_code=np.array([app, area]),
                        g_code=cent.copy(),
                        velocity=np.zeros(2),
                        ref_area=area,
                    )
                )
                self.next_label += 1

        return self.slots

    def _step_appearance(self, comps, used):
        """Feature-similarity baseline: matches purely by appearance code, ignoring
        motion extrapolation and topological surface continuity."""
        for s in self.slots:
            best, best_cost = None, np.inf
            for j, (cent, app, _area) in enumerate(comps):
                if used[j]:
                    continue
                app_diff = abs(app - s.i_code[0])
                dist = float(np.linalg.norm(cent - s.g_code))
                if app_diff == 0 and dist < best_cost and dist <= self.max_speed * 2.5:
                    best, best_cost = j, dist
            if best is not None:
                used[best] = True
                cent, app, area = comps[best]
                s.g_code = cent
                s.i_code = np.array([app, area])
                s.alive = True
                s.hidden = False
            else:
                s.alive = False
                s.hidden = True

        for j, (cent, app, area) in enumerate(comps):
            if not used[j]:
                self.slots.append(
                    AblationSlot(
                        label=self.next_label,
                        i_code=np.array([app, area]),
                        g_code=cent.copy(),
                        velocity=np.zeros(2),
                        ref_area=area,
                    )
                )
                self.next_label += 1
        return self.slots


def simulate_spatial_trial(
    *,
    H: int = 96,
    W: int = 128,
    radius: int = 4,
    occ_width: int = 12,
    turn_deg: float = 0.0,
    n_distractors: int = 2,
    appearance_collision: bool = False,
    appearance_change: bool = False,
    blink_occlusion: bool = False,
    jitter_sd: float = 0.12,
    seed: int = 0,
):
    """Generate a multi-object spatial-occluder trial.

    Object 0 (target) starts on the left and moves across a vertical occluder
    centered at x = W // 2 of width ``occ_width``. While behind the occluder,
    its heading rotates by ``turn_deg``. Distractor objects move elsewhere in
    the arena without overlapping the target at start.
    """
    rng = np.random.default_rng(seed)
    occ_x0 = W // 2 - occ_width // 2
    occ_x1 = occ_x0 + occ_width

    # Target trajectory setup
    speed = 1.6
    angle0 = float(rng.uniform(-0.18, 0.18))
    vx0, vy0 = speed * np.cos(angle0), speed * np.sin(angle0)
    # Start ~22 px left of the occluder so we get ~11 visible pre-occlusion frames.
    tx = float(occ_x0 - 22.0)
    ty = float(rng.uniform(28.0, H - 28.0))
    target_app = int(rng.integers(2, 10))

    # Distractors placed in upper/lower lanes away from target y
    distractors = []
    lanes = [y for y in [14.0, H - 14.0, H / 2] if abs(y - ty) > 16.0]
    for d_idx in range(n_distractors):
        dy = lanes[d_idx % len(lanes)] + float(rng.uniform(-3.0, 3.0))
        dx = float(rng.uniform(18.0, W - 18.0))
        dvx = float(rng.choice([-1.2, 1.2]))
        dvy = float(rng.uniform(-0.15, 0.15))
        d_app = target_app if appearance_collision else int(rng.integers(11, 20))
        distractors.append([dx, dy, dvx, dvy, d_app])

    n_frames = 38
    turned = False
    frames = []
    yy, xx = np.ogrid[:H, :W]

    for t in range(n_frames):
        # Rotate heading when target center reaches midpoint of occluder
        if not turned and tx >= (occ_x0 + occ_x1) / 2:
            turned = True
            rad = np.deg2rad(turn_deg)
            c, s = np.cos(rad), np.sin(rad)
            vx0, vy0 = c * vx0 - s * vy0, s * vx0 + c * vy0
            if appearance_change:
                target_app = target_app + 10

        tx = float(np.clip(tx + vx0 + rng.normal(0, jitter_sd), radius + 1, W - radius - 1))
        ty = float(np.clip(ty + vy0 + rng.normal(0, jitter_sd), radius + 1, H - radius - 1))

        grid = np.zeros((H, W), dtype=int)
        # Render distractors
        d_positions = []
        for d in distractors:
            d[0] = float(
                np.clip(d[0] + d[2] + rng.normal(0, jitter_sd), radius + 1, W - radius - 1)
            )
            d[1] = float(
                np.clip(d[1] + d[3] + rng.normal(0, jitter_sd), radius + 1, H - radius - 1)
            )
            if d[0] <= radius + 2 or d[0] >= W - radius - 2:
                d[2] = -d[2]
            mask_d = (xx - d[0]) ** 2 + (yy - d[1]) ** 2 <= radius**2
            grid[mask_d] = int(d[4])
            d_positions.append((d[0], d[1]))

        # Render target (unless instantaneous blink dropout is active inside zone)
        mask_t = (xx - tx) ** 2 + (yy - ty) ** 2 <= radius**2
        in_blink = blink_occlusion and (occ_x0 <= tx <= occ_x1)
        if not in_blink:
            grid[mask_t] = target_app

        # Draw spatial occluder on top when not using pure blink dropout
        if occ_width > 0 and not blink_occlusion:
            grid[:, occ_x0:occ_x1] = -1

        vis_pixels = int(np.sum(grid[mask_t] == target_app))
        frames.append(
            {
                "t": t,
                "grid": grid,
                "target_pos": np.array([tx, ty]),
                "distractor_pos": d_positions,
                "target_vis_pixels": vis_pixels,
                "occ_bounds": (occ_x0, occ_x1),
            }
        )
    return frames


def evaluate_trial(frames: list[dict], tracker: ControlledTracker) -> dict:
    """Score persistence recall and slot precision on one simulated trial."""
    tracker.reset()
    full_area = 45  # unoccluded radius-4 disk is ~49 pixels
    pre_label = None
    post_label = None
    entered_occlusion = False

    for f in frames:
        slots = tracker.step(f["grid"])
        tpos = f["target_pos"]
        vis = f["target_vis_pixels"]
        live = [s for s in slots if s.alive]
        nearest = None
        if live:
            dists = [float(np.linalg.norm(s.g_code - tpos)) for s in live]
            if min(dists) <= tracker.bind_radius:
                nearest = live[int(np.argmin(dists))].label

        if vis < full_area:
            entered_occlusion = True

        # Lock pre_label strictly BEFORE the target ever touches the occluder
        if not entered_occlusion and vis >= full_area and nearest is not None:
            pre_label = nearest
        # Evaluate post_label once the target has emerged after occlusion (t >= 26)
        elif entered_occlusion and f["t"] >= 26 and vis >= full_area:
            if post_label is None and nearest is not None:
                post_label = nearest

    persisted = int(pre_label is not None and post_label == pre_label)
    n_true_objects = 1 + len(frames[0]["distractor_pos"])
    n_spawned = len(tracker.slots)
    spurious_slots = max(0, n_spawned - n_true_objects)
    slot_precision = n_true_objects / max(n_spawned, 1)
    return {
        "persisted": persisted,
        "n_true": n_true_objects,
        "n_spawned": n_spawned,
        "spurious_slots": spurious_slots,
        "slot_precision": float(slot_precision),
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def simulate_neural_timecourse(
    *,
    n_seeds: int = 8,
    n_trials_per_id: int = 30,
    n_cells: int = 32,
    n_bins: int = 24,
    dt_ms: float = 50.0,
    tau_rate_ms: float = 160.0,
):
    """Time-resolved neural simulation across Visible -> Occluded -> Re-emerged.

    Bins 0..5 (0-300 ms): Visible pre-occlusion.
    Bins 6..17 (300-900 ms): Full occlusion (600 ms hidden).
      - Visual appearance drive to firing rates decays exponentially with tau_rate_ms
        (matching Zhu et al. 2026 STS rate decay to chance ~350-400 ms).
      - Forward-model velocity/pose drive to firing rates continues.
      - Shared latent co-fluctuation on identity-owned cells persists when
        task_relevant=True (dorsal task-demanded regime) and decays when False.
    Bins 18..23 (900-1200 ms): Re-emergence.
    """
    times_ms = np.arange(n_bins) * dt_ms
    occ_start, occ_end = 6, 18

    out = {}
    for regime_name, task_rel in [("task_demanded", True), ("passive", False)]:
        rate_id_acc = np.zeros((n_seeds, n_bins))
        corr_id_acc = np.zeros((n_seeds, n_bins))
        pose_r2 = np.zeros((n_seeds, n_bins))

        for s in range(n_seeds):
            rng = np.random.default_rng(1000 + s)
            W_g = rng.normal(0, 0.9, size=(n_cells, 2))
            W_i = rng.normal(0, 0.75, size=(n_cells, 2))
            own0 = rng.random(n_cells) < 0.45
            own1 = ~own0 & (rng.random(n_cells) < 0.75)
            ownership = [own0, own1]

            # Sub-bin fast samples (n_fast=60 within each 50ms window) to estimate
            # short-timescale pairwise correlation (<100ms CCG analog) vs mean rate.
            n_fast = 60
            for b in range(n_bins):
                in_occ = occ_start <= b < occ_end
                if not in_occ:
                    vis_gain = (
                        1.0 if b < occ_start else (1.0 - np.exp(-(b - occ_end + 1) * dt_ms / 90.0))
                    )
                    corr_gain = 1.0
                else:
                    elapsed = (b - occ_start + 1) * dt_ms
                    vis_gain = float(np.exp(-elapsed / tau_rate_ms))
                    corr_gain = 1.0 if task_rel else float(np.exp(-elapsed / tau_rate_ms))

                rate_X, corr_X, y_id, y_pose = [], [], [], []
                for ident in (0, 1):
                    for _tr in range(n_trials_per_id):
                        pose = rng.uniform(-1.5, 1.5, size=2)
                        trial_drift = rng.normal(0, 0.48, size=n_cells)
                        mean_vec = W_g @ pose + vis_gain * W_i[:, ident] + trial_drift
                        samples = mean_vec[None, :] + rng.normal(0, 0.72, size=(n_fast, n_cells))
                        if corr_gain > 0.02:
                            shared = rng.normal(0, 0.44 * corr_gain, size=n_fast)
                            samples[:, ownership[ident]] += shared[:, None]
                        rate_X.append(samples.mean(axis=0))
                        # Off-diagonal correlation upper-triangle features (no template)
                        cmat = np.corrcoef(samples.T)
                        iu = np.triu_indices(n_cells, k=1)
                        corr_X.append(cmat[iu])
                        y_id.append(ident)
                        y_pose.append(pose)

                rate_X = np.asarray(rate_X)
                corr_X = np.asarray(corr_X)
                y_id = np.asarray(y_id)
                y_pose = np.asarray(y_pose)

                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
                r_scores, c_scores, p_scores = [], [], []
                for tr_i, te_i in skf.split(rate_X, y_id):
                    clf_r = LogisticRegression(max_iter=1000).fit(rate_X[tr_i], y_id[tr_i])
                    r_scores.append(float(clf_r.score(rate_X[te_i], y_id[te_i])))

                    clf_c = LogisticRegression(max_iter=1000).fit(corr_X[tr_i], y_id[tr_i])
                    c_scores.append(float(clf_c.score(corr_X[te_i], y_id[te_i])))

                    reg_p = Ridge(alpha=1.0).fit(rate_X[tr_i], y_pose[tr_i])
                    p_scores.append(float(reg_p.score(rate_X[te_i], y_pose[te_i])))

                rate_id_acc[s, b] = np.mean(r_scores)
                corr_id_acc[s, b] = np.mean(c_scores)
                pose_r2[s, b] = np.mean(p_scores)

        out[regime_name] = {
            "times_ms": times_ms.tolist(),
            "occ_window_ms": [float(occ_start * dt_ms), float(occ_end * dt_ms)],
            "rate_id_mean": rate_id_acc.mean(axis=0).tolist(),
            "rate_id_ci95": (1.96 * rate_id_acc.std(axis=0, ddof=1) / np.sqrt(n_seeds)).tolist(),
            "corr_id_mean": corr_id_acc.mean(axis=0).tolist(),
            "corr_id_ci95": (1.96 * corr_id_acc.std(axis=0, ddof=1) / np.sqrt(n_seeds)).tolist(),
            "pose_r2_mean": pose_r2.mean(axis=0).tolist(),
            "pose_r2_ci95": (1.96 * pose_r2.std(axis=0, ddof=1) / np.sqrt(n_seeds)).tolist(),
        }
    return out
