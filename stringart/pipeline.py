"""Settings dict -> processed image -> solved result. Shared by the UI and the explorer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .board import Board
from .preprocess import Tone, prepare
from .solver import Result, solve
from .weights import Ellipse, detect_face, weight_map


@dataclass
class Prepared:
    board: Board
    image: np.ndarray            # brightness in [0, 1] on the solver canvas
    weights: np.ndarray
    mask: np.ndarray
    face: Ellipse | None         # the ellipse actually used (auto or manual)
    detected: Ellipse | None     # what auto-detection found, whatever the mode


def make_board(s: dict) -> Board:
    return Board(s["shape"], s["width_mm"], s["height_mm"], s["pegs"])


def prepare_from_settings(photo: Image.Image, s: dict, solver_res: int | None = None) -> Prepared:
    board = make_board(s)
    canvas = board.canvas_size(solver_res or s["solver_res"])
    tone = Tone(s["brightness"], s["contrast"], s["gamma"], s["local"], s["sharpen"])
    image = prepare(photo, canvas, board.aspect, zoom=s["zoom"], offset_x=s["off_x"],
                    offset_y=s["off_y"], tone=tone, remove_bg=s["remove_bg"],
                    bg_shade=s["bg_shade"], bg_model=s["bg_model"])
    mask = board.mask(canvas)
    detected = detect_face(image)
    face = {"auto": detected,
            "manual": Ellipse(s["cx"], s["cy"], s["rx"], s["ry"]),
            "off": None}[s["face_mode"]]
    weights = weight_map(image, mask, face=face, face_weight=s["face_weight"],
                         feather=s["feather"], edge_weight=s["edge_weight"])
    return Prepared(board, image, weights, mask, face, detected)


def solve_from_settings(p: Prepared, s: dict) -> Result:
    return solve(p.board, p.image, p.weights, n_lines=s["n_lines"], thread_mm=s["thread_mm"],
                 darkness=s["darkness"], penalty=s["penalty"], min_gap=s["min_gap"])
