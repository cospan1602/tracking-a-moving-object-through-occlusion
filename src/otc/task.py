"""Synthetic occlusion/swap task for the object-tracking-column benchmark.

Generates a 2D grid-world "video" of moving objects with distinct shapes and
colors, an occluder that can hide them, and optional identity swaps. The task
is the minimal substrate for the two falsifiable predictions:

  P1 — does a surface-contiguity tracker keep identity through occlusion?
  P2 — does the representation factorize I (shape/color) from G (position)?

Objects are rendered as connected regions on a grid, so "surface contiguity"
is a concrete, measurable property (connected foreground components).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ObjectState:
    """A single object's intrinsic + pose state at one time step."""

    oid: int           # persistent object id (ground truth)
    shape: int         # intrinsic property 1 (shape class)
    color: int         # intrinsic property 2 (color class)
    x: float           # pose: center x
    y: float           # pose: center y
    radius: int = 4    # footprint radius in grid cells


@dataclass
class Frame:
    """One rendered frame.

    grid : (H, W) int — 0 background, -1 occluder, else appearance code.
    positions : (n_objects, 2) float — an immutable SNAPSHOT of each object's
                (x, y) at this frame (from ObjectState, which is live).
    visible : bool array over objects — whether currently (partially) visible.
    """

    grid: np.ndarray
    positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    visible: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))


class TaskGenerator:
    """Streams of frames with controllable occlusion and swaps."""

    def __init__(self, H=64, W=64, n_objects=3, n_shapes=5, n_colors=5, seed=0):
        self.H, self.W = H, W
        self.n_objects = n_objects
        self.n_shapes = n_shapes
        self.n_colors = n_colors
        self.rng = np.random.default_rng(seed)
        self.objects: list[ObjectState] = []
        self._reset()

    def _reset(self):
        self.objects = []
        for oid in range(self.n_objects):
            self.objects.append(
                ObjectState(
                    oid=oid,
                    shape=int(self.rng.integers(0, self.n_shapes)),
                    color=int(self.rng.integers(0, self.n_colors)),
                    x=float(self.rng.uniform(10, self.W - 10)),
                    y=float(self.rng.uniform(10, self.H - 10)),
                )
            )

    def _render_grid(self, visible_mask: np.ndarray, occluder_bounds=None):
        g = np.zeros((self.H, self.W), dtype=int)
        # Draw each visible object as a filled disk (contiguous region).
        # Cell value encodes APPEARANCE (shape,color), NOT identity — so a
        # tracker that only reads appearance cannot recover the persistent id.
        for st, vis in zip(self.objects, visible_mask, strict=True):
            if not vis:
                continue
            appearance = int(st.color * self.n_shapes + st.shape) + 1
            yy, xx = np.ogrid[: self.H, : self.W]
            mask = (xx - st.x) ** 2 + (yy - st.y) ** 2 <= st.radius ** 2
            g[mask] = appearance
        # Occluder drawn LAST (on top) so objects passing behind it are hidden.
        if occluder_bounds is not None:
            (x0, x1), (y0, y1) = occluder_bounds
            g[y0:y1, x0:x1] = -1
        return g

    def step(self, *, occlude: set[int] | None = None) -> Frame:
        """Advance one frame; optionally occlude specific object ids."""
        occlude = occlude or set()
        visible = np.array([o.oid not in occlude for o in self.objects])
        grid = self._render_grid(visible)
        positions = np.array([[o.x, o.y] for o in self.objects])
        return Frame(grid=grid, positions=positions, visible=visible)

    def move(self, oid, dx, dy):
        o = self.objects[oid]
        o.x = float(np.clip(o.x + dx, 2, self.W - 2))
        o.y = float(np.clip(o.y + dy, 2, self.H - 2))

    def change_appearance(self, oid, shape=None, color=None):
        """Change an object's intrinsic (appearance) properties, keeping identity.

        The trailing (surface-contiguity) identity is unchanged; only the
        intrinsic code I (shape/color) changes. This is the "appearance change
        without identity change" failure-mode probe.
        """
        o = self.objects[oid]
        if shape is not None:
            o.shape = shape % self.n_shapes
        if color is not None:
            o.color = color % self.n_colors

    def swap_positions(self, oid_a, oid_b):
        a, b = self.objects[oid_a], self.objects[oid_b]
        a.x, b.x = b.x, a.x
        a.y, b.y = b.y, a.y

    def occlusion_episode(self, oid, frames_before=5, frames_hidden=6, frames_after=8,
                          reverse_during_hidden=False):
        """Yield frames: visible -> occluded -> reappears.

        The object moves at a CONSTANT velocity throughout (so a physics-forward
        model extrapolates it exactly). If ``reverse_during_hidden``, the object
        REVERSES direction while hidden, making its reappearance position
        unpredictable from its pre-occlusion velocity — the "unpredictable
        occlusion" failure mode.
        """
        frames = []
        dx, dy = 1.0, 0.3
        for _ in range(frames_before):
            self.move(oid, dx, dy)
            frames.append((self.step(), False))
        if reverse_during_hidden:
            dx, dy = -dx, -dy
        for _ in range(frames_hidden):
            self.move(oid, dx, dy)
            frames.append((self.step(occlude={oid}), True))
        for _ in range(frames_after):
            self.move(oid, dx, dy)
            frames.append((self.step(), False))
        return frames

    def partial_occlusion_episode(self, oid, band_x=(30, 34), band_y=(0, None),
                                  frames_before=5, frames_inside=8, frames_after=8):
        """Yield frames where the object slides BEHIND a vertical occluder band.

        Unlike ``occlusion_episode`` (which fully hides the object), here an
        occluder band covers the object only where they overlap, so the object
        remains PARTIALLY visible as a crescent. This is the accretion/deletion
        (occluding-contour) case of Tsao & Tsao (2022).
        """
        frames = []
        for _ in range(frames_before):
            self.move(oid, 1.0, 0.2)
            frames.append((self.step(), False))
        for _ in range(frames_inside):
            self.move(oid, 1.0, 0.2)
            frames.append((self.step_with_occluder(band_x, band_y), False))
        for _ in range(frames_after):
            self.move(oid, 1.0, 0.2)
            frames.append((self.step(), False))
        return frames

    def step_with_occluder(self, band_x, band_y):
        """Render one frame with a static occluder band (without moving objects)."""
        visible = np.array([True] * len(self.objects))
        (x0, x1) = band_x
        (y0, y1) = band_y
        y0 = 0 if y0 is None else y0
        y1 = self.H if y1 is None else y1
        grid = self._render_grid(visible, occluder_bounds=((x0, x1), (y0, y1)))
        positions = np.array([[o.x, o.y] for o in self.objects])
        return Frame(grid=grid, positions=positions, visible=visible)