"""Photo loading, background removal, cropping to the board, and tone adjustments."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# rembg models worth offering. isnet-general-use gives the cleanest hair edges;
# u2netp is tiny (~4 MB) and fast but rougher.
BG_MODELS = ("isnet-general-use", "u2net_human_seg", "u2net", "u2netp")


def load_image(src: str | Path | bytes) -> Image.Image:
    """Load a photo from a path or raw bytes, honouring EXIF rotation (phone photos)."""
    img = Image.open(io.BytesIO(src)) if isinstance(src, (bytes, bytearray)) else Image.open(src)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def image_key(img: Image.Image) -> str:
    """Stable hash of an image's pixels, used to cache slow background removal."""
    return hashlib.sha1(img.tobytes() + str(img.size).encode()).hexdigest()


@lru_cache(maxsize=4)
def _rembg_session(model: str):
    from rembg import new_session  # imported lazily: slow import, optional feature

    return new_session(model)


_cutout_cache: dict[tuple[str, str], Image.Image] = {}


def cutout(img: Image.Image, model: str = BG_MODELS[0]) -> Image.Image:
    """Return an RGBA cutout of the subject. Cached per (image, model).

    The first call for a model downloads it (~4-180 MB) to ~/.u2net.
    """
    key = (image_key(img), model)
    if key not in _cutout_cache:
        from rembg import remove

        _cutout_cache[key] = remove(img, session=_rembg_session(model)).convert("RGBA")
    return _cutout_cache[key]


def replace_background(img: Image.Image, shade: int = 255, model: str = BG_MODELS[0]) -> Image.Image:
    """Remove the background and put the subject on a flat gray of ``shade`` (255 = white)."""
    rgba = cutout(img, model)
    bg = Image.new("RGBA", rgba.size, (shade, shade, shade, 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def crop_to_aspect(img: Image.Image, aspect: float, zoom: float = 1.0,
                   offset_x: float = 0.0, offset_y: float = 0.0) -> Image.Image:
    """Crop ``img`` to width/height ``aspect``.

    zoom >= 1 crops tighter. offset_x/offset_y in [-1, 1] move the crop centre
    left/right and up/down by up to half the image; the crop is clamped to the image.
    """
    w, h = img.size
    if w / h > aspect:
        cw, ch = h * aspect, h
    else:
        cw, ch = w, w / aspect
    zoom = max(zoom, 1.0)
    cw, ch = cw / zoom, ch / zoom
    cx = w / 2 + offset_x * w / 2
    cy = h / 2 + offset_y * h / 2
    left = min(max(cx - cw / 2, 0), w - cw)
    top = min(max(cy - ch / 2, 0), h - ch)
    return img.crop((round(left), round(top), round(left + cw), round(top + ch)))


@dataclass
class Tone:
    brightness: float = 0.0   # added after contrast, in [−1, 1]
    contrast: float = 1.0     # multiplier around mid-gray
    gamma: float = 1.0        # >1 darkens mid-tones, <1 lightens them
    local_contrast: float = 0.0  # CLAHE clip limit; 0 = off. Pulls out facial detail.
    sharpen: float = 0.0      # unsharp-mask amount


def adjust(gray: np.ndarray, tone: Tone) -> np.ndarray:
    """Apply tone adjustments to a uint8 grayscale image; returns float32 in [0, 1]."""
    if tone.local_contrast > 0:
        clahe = cv2.createCLAHE(clipLimit=float(tone.local_contrast), tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    g = gray.astype(np.float32) / 255.0
    g = (g - 0.5) * tone.contrast + 0.5 + tone.brightness
    g = np.clip(g, 0, 1) ** tone.gamma
    if tone.sharpen > 0:
        blur = cv2.GaussianBlur(g, (0, 0), sigmaX=1.5)
        g = g + tone.sharpen * (g - blur)
    return np.clip(g, 0, 1).astype(np.float32)


def prepare(img: Image.Image, canvas: tuple[int, int], aspect: float, *, zoom: float = 1.0,
            offset_x: float = 0.0, offset_y: float = 0.0, tone: Tone | None = None,
            remove_bg: bool = False, bg_shade: int = 255, bg_model: str = BG_MODELS[0]) -> np.ndarray:
    """Full pipeline: photo -> (height_px, width_px) float32 brightness image in [0, 1]."""
    if remove_bg:
        img = replace_background(img, bg_shade, bg_model)
    img = crop_to_aspect(img, aspect, zoom, offset_x, offset_y)
    img = img.resize(canvas, Image.LANCZOS)
    gray = np.asarray(img.convert("L"))
    return adjust(gray, tone or Tone())
