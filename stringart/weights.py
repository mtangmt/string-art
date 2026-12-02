"""Importance maps: tell the solver which parts of the image deserve thread first.

Two ways to mark the face, so you can compare them:
  * auto   - OpenCV face detection places an ellipse around the largest face
  * manual - you place the ellipse yourself (centre + radii, as canvas fractions)
Both produce the same kind of soft ellipse; ``weight_map`` turns it into weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np


@dataclass
class Ellipse:
    """Face region in canvas fractions: centre (cx, cy) and radii (rx, ry), all in [0, 1]."""
    cx: float = 0.5
    cy: float = 0.45
    rx: float = 0.22
    ry: float = 0.30


@lru_cache(maxsize=1)
def _cascade() -> cv2.CascadeClassifier:
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_face(image: np.ndarray) -> Ellipse | None:
    """Find the largest face in a [0, 1] grayscale canvas and return an ellipse around it.

    Haar boxes cover roughly brows-to-mouth, so the ellipse is enlarged to include
    the forehead and chin. Returns None if no face is found.
    """
    h, w = image.shape
    gray = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    gray = cv2.equalizeHist(gray)
    min_side = max(24, int(0.08 * min(h, w)))
    faces = _cascade().detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5,
                                        minSize=(min_side, min_side))
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return Ellipse(cx=(x + fw / 2) / w, cy=(y + fh * 0.55) / h,
                   rx=0.62 * fw / w, ry=0.80 * fh / h)


def ellipse_mask(shape: tuple[int, int], e: Ellipse, feather: float = 0.25) -> np.ndarray:
    """Soft (h, w) mask in [0, 1]: 1 inside the ellipse, fading to 0 over ``feather``
    (a fraction of the radius) outside it."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rx, ry = max(e.rx * w, 1.0), max(e.ry * h, 1.0)
    r = np.sqrt(((xx - e.cx * w) / rx) ** 2 + ((yy - e.cy * h) / ry) ** 2)
    if feather <= 0:
        return (r <= 1).astype(np.float32)
    return np.clip(1 - (r - 1) / feather, 0, 1).astype(np.float32)


def edge_map(image: np.ndarray) -> np.ndarray:
    """Normalised gradient magnitude in [0, 1]: high on eyes, brows, lips, jawline."""
    blur = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    hi = np.percentile(mag, 99) or 1.0
    return np.clip(mag / hi, 0, 1).astype(np.float32)


def weight_map(image: np.ndarray, board_mask: np.ndarray, *, face: Ellipse | None = None,
               face_weight: float = 2.0, feather: float = 0.25,
               edge_weight: float = 0.0) -> np.ndarray:
    """Per-pixel importance for the solver. 1 = normal, 0 = ignore (outside the board).

    face_weight multiplies importance inside the face ellipse; edge_weight adds
    importance on strong edges (feature lines), scaled by the face mask when a face
    is given so hair edges don't win.
    """
    w = np.ones_like(image, dtype=np.float32)
    fmask = None
    if face is not None and face_weight != 1.0:
        fmask = ellipse_mask(image.shape, face, feather)
        w += (face_weight - 1.0) * fmask
    if edge_weight > 0:
        edges = edge_map(image)
        if fmask is not None:
            edges = edges * (0.3 + 0.7 * fmask)
        w += edge_weight * edges
    return (w * board_mask).astype(np.float32)
