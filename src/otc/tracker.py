"""Surface-contiguity tracker — the mechanism core of the object-tracking column.

Tracks persistent objects across frames using ONLY spatial contiguity (which
connected region is where), NOT by reading an identity label. This is the
learning-free "topological" principle of Tsao & Tsao (2022), reduced to a
concrete grid-world mechanism.

A slot holds:
  I  — intrinsic code (shape/color, read from the region's appearance)
  G  — pose (position), updated from motion

Key behaviors:
  - A newly appeared region near an existing slot's trajectory -> same slot
    (contiguity), even if its appearance changed.
  - A slot whose region vanishes (occluded) stays "hidden", retaining I and its
    last G, until a region reappears near it -> re-binds (persistence).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class Slot:
    label: int              # persistent tracker-assigned id
    i_code: np.ndarray      # intrinsic code (appearance: shape, color)
    g_code: np.ndarray      # pose code (x, y)
    alive: bool = True      # currently visible (has a region)
    hidden: bool = False    # occluded but persisted
    last_pos: np.ndarray = None   # last known position (for occlusion re-bind)
    velocity: np.ndarray = None   # current velocity (for physics extrapolation)
    area: float = 0.0       # last region area (for accretion detection)


class SurfaceTracker:
    """Assigns persistent labels to foreground regions by spatial contiguity.

    Persistence through occlusion uses a constant-velocity ("intuitive physics")
    forward model: a hidden slot extrapolates its position each frame, so the
    reappearing region is re-bound to the correct slot even if it has moved far
    while occluded. This is the temporal-consistency prior of Tsao's framework.
    """

    def __init__(self, bind_radius=6.0, max_speed=12.0, bridge_radius=10.0):
        self.bind_radius = bind_radius
        self.max_speed = max_speed
        self.bridge_radius = bridge_radius
        self.slots: list[Slot] = []
        self.next_label = 0

    def _components(self, grid: np.ndarray):
        """Foreground connected components -> list of (centroid, region_mask)."""
        fg = grid > 0
        if not fg.any():
            return []
        lab, n = ndimage.label(fg)
        comps = []
        for i in range(1, n + 1):
            mask = lab == i
            ys, xs = np.where(mask)
            comps.append((np.array([xs.mean(), ys.mean()]), mask))
        return comps

    def _region_appearance(self, grid, mask):
        """Intrinsic code from a region: (mean value, area)."""
        return np.array([grid[mask].mean(), float(mask.sum())])

    def step(self, grid: np.ndarray) -> list[Slot]:
        """Process one frame; return the list of slots (visible + hidden)."""
        comps = self._components(grid)
        used = [False] * len(comps)

        # 0. Extrapolate hidden slots (physics forward model) before matching.
        for s in self.slots:
            if s.hidden and s.velocity is not None:
                s.last_pos = s.last_pos + s.velocity

        # 1. Match visible regions to alive slots by nearest position (contiguity).
        for s in self.slots:
            if not s.alive:
                continue
            best = None
            best_d = np.inf
            for j, (cent, _) in enumerate(comps):
                if used[j]:
                    continue
                d = np.linalg.norm(cent - s.g_code)
                if d < best_d and d <= self.max_speed:
                    best, best_d = j, d
            if best is not None:
                used[best] = True
                cent, mask = comps[best]
                old_pos = s.g_code.copy()
                new_area = float(mask.sum())
                new_velocity = cent - old_pos
                # Accretion/deletion: a shrinking region is being occluded, so its
                # centroid recedes (an artifact). Freeze the velocity rather than
                # trusting the receding centroid. (A fully-visible object moving
                # keeps constant area, so any shrink signals occlusion.)
                if s.area > 0 and new_area < s.area * 0.95 and s.velocity is not None:
                    s.velocity = s.velocity  # freeze (object is being occluded)
                else:
                    s.velocity = new_velocity
                s.g_code = cent
                s.area = new_area
                s.i_code = self._region_appearance(grid, mask)
                s.last_pos = cent.copy()
                s.hidden = False
            else:
                # Region vanished -> occluded, persist the slot.
                s.alive = False
                s.hidden = True
                s.last_pos = s.g_code.copy()

        # 2. Re-bind hidden slots to nearby predicted positions.
        for s in self.slots:
            if s.alive or not s.hidden:
                continue
            for j, (cent, _) in enumerate(comps):
                if used[j]:
                    continue
                if np.linalg.norm(cent - s.last_pos) <= self.bind_radius:
                    used[j] = True
                    cent, mask = comps[j]
                    s.velocity = cent - s.last_pos
                    s.g_code = cent
                    s.i_code = self._region_appearance(grid, mask)
                    s.alive = True
                    s.hidden = False
                    break

        # 2.5. Co-motion bridge (accretion/deletion heuristic). When a surface
        # splits across an occluding contour (one region becomes two crescents),
        # the two pieces belong to the SAME object: they are the continuation of
        # one surface in the direction of its motion. Absorb an unmatched region
        # into an alive slot when it lies along that slot's direction of motion.
        for s in self.slots:
            if not s.alive:
                continue
            if s.velocity is None or np.linalg.norm(s.velocity) == 0:
                continue
            for j, (cent, _) in enumerate(comps):
                if used[j]:
                    continue
                delta = cent - s.g_code
                if np.linalg.norm(delta) <= self.bridge_radius and s.velocity @ delta > 0:
                    used[j] = True
                    cent, mask = comps[j]
                    s.i_code = self._region_appearance(grid, mask)
                    # Track the combined surface; combined area keeps the
                    # accretion baseline correct for the next frame.
                    s.area = s.area + float(mask.sum())
                    s.g_code = (s.g_code + cent) / 2
                    s.last_pos = s.g_code.copy()
                    break

        # 3. Unmatched regions -> brand new objects.
        for j, (cent, mask) in enumerate(comps):
            if not used[j]:
                self.slots.append(
                    Slot(
                        label=self.next_label,
                        i_code=self._region_appearance(grid, mask),
                        g_code=cent,
                        last_pos=cent.copy(),
                        velocity=np.zeros(2),
                        area=float(mask.sum()),
                    )
                )
                self.next_label += 1

        return self.slots

    def reset(self):
        self.slots = []
        self.next_label = 0