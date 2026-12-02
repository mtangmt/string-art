"""Board geometry: peg positions, which peg pairs make useful lines, and the board mask."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHAPES = ("circle", "square", "rectangle")


@dataclass(frozen=True)
class Board:
    shape: str = "circle"
    width_mm: float = 250.0
    height_mm: float = 250.0  # ignored for circle/square
    n_pegs: int = 200

    def __post_init__(self):
        if self.shape not in SHAPES:
            raise ValueError(f"shape must be one of {SHAPES}, got {self.shape!r}")
        if self.n_pegs < 3:
            raise ValueError("need at least 3 pegs")

    @property
    def size_mm(self) -> tuple[float, float]:
        """(width, height) of the board's bounding box in mm."""
        if self.shape == "rectangle":
            return float(self.width_mm), float(self.height_mm)
        return float(self.width_mm), float(self.width_mm)

    @property
    def aspect(self) -> float:
        w, h = self.size_mm
        return w / h

    def peg_positions_mm(self) -> np.ndarray:
        """(n_pegs, 2) array of (x, y) in mm. Origin top-left, y down.

        Peg 0 is at the top (circle) or the top-left corner (rectangles); numbering
        runs clockwise.
        """
        n = self.n_pegs
        w, h = self.size_mm
        if self.shape == "circle":
            r = w / 2
            theta = -np.pi / 2 + 2 * np.pi * np.arange(n) / n
            return np.stack([r + r * np.cos(theta), r + r * np.sin(theta)], axis=1)

        # Evenly spaced along the rectangle perimeter, clockwise from top-left.
        perim = 2 * (w + h)
        s = perim * np.arange(n) / n
        pts = np.empty((n, 2))
        for i, d in enumerate(s):
            if d < w:
                pts[i] = (d, 0)
            elif d < w + h:
                pts[i] = (w, d - w)
            elif d < 2 * w + h:
                pts[i] = (w - (d - w - h), h)
            else:
                pts[i] = (0, h - (d - 2 * w - h))
        return pts

    def peg_spacing_mm(self) -> float:
        w, h = self.size_mm
        perim = np.pi * w if self.shape == "circle" else 2 * (w + h)
        return perim / self.n_pegs

    def valid_pairs(self, min_gap: int = 10) -> np.ndarray:
        """(n, n) bool matrix of peg pairs worth drawing a line between.

        Excludes pegs closer than ``min_gap`` positions around the perimeter (tiny
        lines that just darken the rim) and, for rectangles, pairs on the same edge
        (a line lying along the frame edge adds nothing to the image).
        """
        n = self.n_pegs
        idx = np.arange(n)
        ring_dist = np.abs(idx[:, None] - idx[None, :])
        ring_dist = np.minimum(ring_dist, n - ring_dist)
        valid = ring_dist >= max(1, min_gap)

        if self.shape != "circle":
            pts = self.peg_positions_mm()
            w, h = self.size_mm
            eps = 1e-6
            for coord, limits in ((0, (0.0, w)), (1, (0.0, h))):
                for lim in limits:
                    on_edge = np.abs(pts[:, coord] - lim) < eps
                    valid &= ~(on_edge[:, None] & on_edge[None, :])
        np.fill_diagonal(valid, False)
        return valid

    def canvas_size(self, long_side_px: int) -> tuple[int, int]:
        """(width_px, height_px) for a canvas whose longer side is ``long_side_px``."""
        w, h = self.size_mm
        scale = long_side_px / max(w, h)
        return max(2, round(w * scale)), max(2, round(h * scale))

    def peg_positions_px(self, canvas: tuple[int, int]) -> np.ndarray:
        """Peg positions scaled into a canvas of size (width_px, height_px)."""
        w_mm, h_mm = self.size_mm
        cw, ch = canvas
        pts = self.peg_positions_mm()
        out = np.empty_like(pts)
        # Map [0, size_mm] onto pixel centres [0, size_px - 1] so every peg is in bounds.
        out[:, 0] = pts[:, 0] / w_mm * (cw - 1)
        out[:, 1] = pts[:, 1] / h_mm * (ch - 1)
        return out

    def mask(self, canvas: tuple[int, int]) -> np.ndarray:
        """(height_px, width_px) float mask: 1 inside the board, 0 outside."""
        cw, ch = canvas
        if self.shape != "circle":
            return np.ones((ch, cw), dtype=np.float32)
        yy, xx = np.mgrid[0:ch, 0:cw]
        c = (cw - 1) / 2
        return (((xx - c) ** 2 + (yy - c) ** 2) <= c**2).astype(np.float32)
