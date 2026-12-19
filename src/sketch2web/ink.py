"""Photo -> clean ink mask.

Two problems make a photographed sketch harder than a scan: the light is
uneven (a shadow, a lamp on one side) and the paper is textured. The fix is to
divide out a blurred estimate of the background, then binarise locally with
Sauvola, which adapts its threshold to the local contrast instead of assuming
white paper everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config


@dataclass
class InkResult:
    gray: np.ndarray       # illumination-flattened grayscale
    mask: np.ndarray       # uint8, 255 where there is ink
    ink_fraction: float
    stroke_px: float


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def flatten_illumination(gray: np.ndarray, kernel: int) -> np.ndarray:
    """Divide the image by a heavily blurred copy of itself.

    The blur is an estimate of the paper's brightness at each point, shadow
    included; dividing it out leaves ink on a flat white field.
    """
    k = int(kernel) | 1
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    background = cv2.GaussianBlur(background, (0, 0), k / 4.0)
    flat = cv2.divide(gray.astype(np.float32), np.maximum(background.astype(np.float32), 1.0), scale=255.0)
    return np.clip(flat, 0, 255).astype(np.uint8)


def sauvola(gray: np.ndarray, window: int, k: float, r: float = 128.0) -> np.ndarray:
    """Sauvola binarisation: T = m * (1 + k * (s / R - 1))."""
    w = int(window) | 1
    src = gray.astype(np.float32)
    mean = cv2.boxFilter(src, -1, (w, w), normalize=True, borderType=cv2.BORDER_REPLICATE)
    mean_sq = cv2.boxFilter(src * src, -1, (w, w), normalize=True, borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    threshold = mean * (1.0 + k * (std / r - 1.0))
    return (src < threshold).astype(np.uint8) * 255


def remove_specks(mask: np.ndarray, min_area: int, max_area: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            out[labels == label] = 255
    return out


def estimate_stroke(mask: np.ndarray) -> float:
    """Median stroke thickness from the distance transform of the ink mask."""
    if mask.max() == 0:
        return 0.0
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    values = dist[dist > 0]
    if values.size == 0:
        return 0.0
    # Ridge of the distance transform ~ half the stroke width.
    return float(2.0 * np.percentile(values, 82))


def binarize(img: np.ndarray, cfg: Config) -> InkResult:
    gray = to_gray(img)
    flat = flatten_illumination(gray, cfg.ink.background_kernel)
    mask = sauvola(flat, cfg.ink.sauvola_window, cfg.ink.sauvola_k)
    # A gentle closing reconnects pen strokes broken by paper texture.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    h, w = mask.shape[:2]
    max_area = int(cfg.ink.max_component_area_frac * h * w)
    mask = remove_specks(mask, cfg.ink.min_component_area, max_area)
    ink_fraction = float((mask > 0).sum()) / float(h * w)
    return InkResult(flat, mask, ink_fraction, estimate_stroke(mask))
