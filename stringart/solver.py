"""Greedy string-art solver and a physically-based preview renderer.

Model: each thread crossing a pixel covers a fraction ``c`` of it (thread width /
pixel width). Light through n crossings is ~exp(-c * n), so a pixel of target
darkness d needs total coverage -ln(1 - d). The solver works in that coverage space,
which keeps the preview and the solver's idea of "dark enough" consistent.

Greedy loop: from the current peg, score every allowed line by how much it would
reduce the weighted squared error between target and drawn coverage, take the best, subtract that line's coverage, repeat.
Greedy results are prefix-consistent: the first k lines of a 4000-line run are the
k-line answer, so one solve gives previews for every line count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .board import Board

MAX_DARKNESS = 0.95  # cap so pure black doesn't demand infinite thread


@njit(cache=True, nogil=True)
def _line_score(residual, weight, width, x0, y0, x1, y1, coverage, penalty):
    # penalty=1: mean weighted reduction in squared error, r^2 - (r - c)^2 = c(2r - c);
    # lines through already-dark-enough pixels score negative. penalty=0: plain
    # "darkest remaining line", which trades a grayer background for bolder features.
    dx = x1 - x0
    dy = y1 - y0
    n = int(max(abs(dx), abs(dy))) + 1
    half_c = 0.5 * penalty * coverage * np.sqrt(dx * dx + dy * dy) / max(n - 1, 1)
    s = 0.0
    for k in range(n):
        t = k / (n - 1) if n > 1 else 0.0
        idx = int(y0 + dy * t + 0.5) * width + int(x0 + dx * t + 0.5)
        s += weight[idx] * (residual[idx] - half_c)
    return s / n


@njit(cache=True, nogil=True)
def _apply_line(residual, width, x0, y0, x1, y1, coverage):
    dx = x1 - x0
    dy = y1 - y0
    n = int(max(abs(dx), abs(dy))) + 1
    # One sample per pixel step; a diagonal line is longer than n pixels, so scale up.
    c = coverage * np.sqrt(dx * dx + dy * dy) / max(n - 1, 1)
    for k in range(n):
        t = k / (n - 1) if n > 1 else 0.0
        idx = int(y0 + dy * t + 0.5) * width + int(x0 + dx * t + 0.5)
        residual[idx] -= c


@njit(cache=True, nogil=True)
def _solve(residual, weight, width, px, py, valid, n_lines, coverage, penalty, start, avoid_recent):
    n_pegs = px.shape[0]
    seq = np.empty(n_lines + 1, dtype=np.int32)
    scores = np.empty(n_lines, dtype=np.float32)
    recent = np.full(max(avoid_recent, 1), -1, dtype=np.int32)
    seq[0] = start
    cur = start
    count = 0
    for step in range(n_lines):
        best = -1e30
        best_j = -1
        for j in range(n_pegs):
            if not valid[cur, j]:
                continue
            skip = False
            for r in range(avoid_recent):
                if recent[r] == j:
                    skip = True
                    break
            if skip:
                continue
            sc = _line_score(residual, weight, width, px[cur], py[cur], px[j], py[j], coverage, penalty)
            if sc > best:
                best = sc
                best_j = j
        if best_j < 0:
            break
        _apply_line(residual, width, px[cur], py[cur], px[best_j], py[best_j], coverage)
        if avoid_recent > 0:
            recent[step % avoid_recent] = cur
        cur = best_j
        seq[step + 1] = cur
        scores[step] = best
        count += 1
    return seq[: count + 1], scores[:count]


@dataclass
class Result:
    board: Board
    sequence: np.ndarray        # peg indices, len = lines + 1
    scores: np.ndarray          # best line score at each step (falls as the image fills in)
    canvas: tuple[int, int]     # solver canvas (width_px, height_px)

    @property
    def n_lines(self) -> int:
        return len(self.sequence) - 1

    def thread_length_mm(self, lines: int | None = None) -> float:
        seq = self.sequence[: (lines if lines is not None else self.n_lines) + 1]
        pts = self.board.peg_positions_mm()[seq]
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())

    def useful_lines(self, threshold: float = 0.0) -> int:
        """Lines drawn before no remaining line improved the match (score <= threshold).

        Past this point extra thread makes the image darker than the photo - a sign
        the line count is too high for this board size and thread.
        """
        below = np.nonzero(self.scores < threshold)[0]
        return int(below[0]) if len(below) else self.n_lines


def coverage_per_line(board: Board, canvas: tuple[int, int], thread_mm: float) -> float:
    """Fraction of a pixel one thread covers at this canvas resolution."""
    px_mm = board.size_mm[0] / canvas[0]
    return thread_mm / px_mm


def target_coverage(image: np.ndarray, board_mask: np.ndarray) -> np.ndarray:
    """Brightness image in [0, 1] -> coverage each pixel needs (0 = leave bare)."""
    darkness = np.clip(1.0 - image, 0, 1) * MAX_DARKNESS * board_mask
    return (-np.log1p(-darkness)).astype(np.float32)


def solve(board: Board, image: np.ndarray, weights: np.ndarray, *, n_lines: int = 3000,
          thread_mm: float = 0.15, darkness: float = 1.0, penalty: float = 0.5, min_gap: int = 10,
          avoid_recent: int = 20, start_peg: int = 0) -> Result:
    """Run the greedy solver.

    image/weights are (h, w) arrays on the solver canvas. ``darkness`` scales how much
    each simulated line counts (>1 = treat thread as darker, so fewer lines pile up).
    ``penalty`` in [0, 1] is how much the solver avoids darkening light areas: 0 chases
    the darkest lines (bold features, grayer background), 1 minimises squared error
    (clean background, but stops early and can lose features).
    """
    h, w = image.shape
    canvas = (w, h)
    mask = board.mask(canvas)
    residual = target_coverage(image, mask).ravel().copy()
    pegs = board.peg_positions_px(canvas)
    seq, scores = _solve(
        residual, weights.astype(np.float32).ravel(), w,
        pegs[:, 0].astype(np.float64), pegs[:, 1].astype(np.float64),
        board.valid_pairs(min_gap), int(n_lines),
        float(coverage_per_line(board, canvas, thread_mm) * darkness), float(penalty),
        int(start_peg) % board.n_pegs, int(avoid_recent),
    )
    return Result(board=board, sequence=seq, scores=scores, canvas=canvas)


# ---------------------------------------------------------------------------- render

@njit(cache=True, nogil=True)
def _accumulate(cov, px, py, seq, amount):
    h, w = cov.shape
    for i in range(seq.shape[0] - 1):
        x0, y0 = px[seq[i]], py[seq[i]]
        x1, y1 = px[seq[i + 1]], py[seq[i + 1]]
        length = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
        n = int(length * 2) + 1  # half-pixel steps
        step = length / n
        for k in range(n + 1):
            t = k / n
            x = x0 + (x1 - x0) * t
            y = y0 + (y1 - y0) * t
            ix = int(np.floor(x))
            iy = int(np.floor(y))
            fx = x - ix
            fy = y - iy
            a = amount * step
            # bilinear splat
            if 0 <= ix < w and 0 <= iy < h:
                cov[iy, ix] += a * (1 - fx) * (1 - fy)
            if 0 <= ix + 1 < w and 0 <= iy < h:
                cov[iy, ix + 1] += a * fx * (1 - fy)
            if 0 <= ix < w and 0 <= iy + 1 < h:
                cov[iy + 1, ix] += a * (1 - fx) * fy
            if 0 <= ix + 1 < w and 0 <= iy + 1 < h:
                cov[iy + 1, ix + 1] += a * fx * fy


def render(result: Result, lines: int | None = None, *, long_side_px: int = 1000,
           thread_mm: float = 0.15, show_pegs: bool = True,
           surround: float = 0.88) -> np.ndarray:
    """Simulate the finished piece: black thread on a white board. Returns uint8 (h, w).

    ``surround`` is the gray outside a circular board (so the circle edge is visible).
    """
    board = result.board
    canvas = board.canvas_size(long_side_px)
    w, h = canvas
    lines = result.n_lines if lines is None else min(lines, result.n_lines)
    seq = result.sequence[: lines + 1].astype(np.int32)
    pegs = board.peg_positions_px(canvas)
    cov = np.zeros((h, w), dtype=np.float32)
    _accumulate(cov, pegs[:, 0].astype(np.float64), pegs[:, 1].astype(np.float64), seq,
                float(coverage_per_line(board, canvas, thread_mm)))
    img = np.exp(-cov)
    mask = board.mask(canvas)
    img = img * mask + surround * (1 - mask)
    if show_pegs:
        r = max(1, round(long_side_px / 700))
        for x, y in pegs:
            xi, yi = int(round(x)), int(round(y))
            img[max(0, yi - r): yi + r + 1, max(0, xi - r): xi + r + 1] = 0.45
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)
