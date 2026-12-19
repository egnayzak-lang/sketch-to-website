"""Find the sheet of paper in a photo and flatten it.

A phone photo of a sketch is a quadrilateral seen in perspective, usually on a
desk, often with a shadow across it. Everything downstream works in page
coordinates, so this stage has one job: return a rectangular image of the page
as if the camera had been square to it.

If no plausible sheet is found (an already-cropped scan, a screenshot, a very
tight photo) it falls back to the whole frame with a small margin, and says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .config import Config
from .geometry import Box, order_quad, quad_area, quad_side_lengths


@dataclass
class Rectified:
    image: np.ndarray          # BGR, canonical page size
    quad: Optional[np.ndarray] # 4x2 in source pixels, None when not found
    method: str                # "sheet" | "frame"
    source_size: tuple
    scale: float               # source px -> page px
    confidence: float


def load_image(data: bytes | str | np.ndarray) -> np.ndarray:
    """Read an image from bytes, a path or an array, applying EXIF rotation."""
    if isinstance(data, np.ndarray):
        return data
    if isinstance(data, str):
        raw = np.fromfile(data, dtype=np.uint8)
    else:
        raw = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode the image")
    return img


def _resize_for_work(img: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    if w <= max_width:
        return img, 1.0
    scale = max_width / float(w)
    resized = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return resized, scale


def find_sheet(img: np.ndarray, cfg: Config) -> tuple[Optional[np.ndarray], float]:
    """Return the page quadrilateral and a 0..1 confidence."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    best, best_score = None, 0.0
    for lo, hi in ((40, 120), (20, 70)):
        edges = cv2.Canny(gray, lo, hi)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(w * h)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
            area = cv2.contourArea(contour)
            if area < cfg.page.min_sheet_area * frame_area:
                continue
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            quad = order_quad(approx.reshape(4, 2).astype(np.float32))
            qw, qh = quad_side_lengths(quad)
            if qh <= 1 or qw / qh < cfg.page.min_aspect or qw / qh > cfg.page.max_aspect:
                continue
            # The paper must be brighter than what surrounds it.
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [quad.astype(np.int32)], 255)
            inner = mask > 0
            if inner.sum() < 0.1 * frame_area:
                continue
            inside = float(gray[inner].mean())
            outside = float(gray[~inner].mean()) if (~inner).any() else 0.0
            contrast = inside - outside
            if contrast < cfg.page.min_contrast or inside < cfg.page.min_paper_level:
                continue
            score = (area / frame_area) * min(1.0, contrast / 50.0 + 0.4)
            if score > best_score:
                best, best_score = quad, score
    return best, float(min(1.0, best_score))


def rectify(img: np.ndarray, cfg: Config) -> Rectified:
    """Detect the page and warp it to a canonical rectangle."""
    work, scale = _resize_for_work(img, cfg.page.max_input_width)
    quad, confidence = (None, 0.0)
    if cfg.page.detect_sheet:
        quad, confidence = find_sheet(work, cfg)

    if quad is None:
        h, w = work.shape[:2]
        trim = cfg.page.border_trim
        x0, y0 = int(w * trim), int(h * trim)
        x1, y1 = int(w * (1 - trim)), int(h * (1 - trim))
        cropped = work[y0:y1, x0:x1]
        out = _resize_to_width(cropped, cfg.page.target_width)
        return Rectified(out, None, "frame", (img.shape[1], img.shape[0]),
                         out.shape[1] / max(1, cropped.shape[1]),
                        1.0 if cropped.size else 0.0)

    qw, qh = quad_side_lengths(quad)
    target_w = cfg.page.target_width
    target_h = int(round(target_w * qh / max(qw, 1.0)))
    target_h = max(200, min(target_h, int(target_w * 4)))
    dst = np.array([[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(order_quad(quad), dst)
    warped = cv2.warpPerspective(work, matrix, (target_w, target_h), flags=cv2.INTER_CUBIC)
    quad_full = quad / max(scale, 1e-6)
    return Rectified(warped, quad_full, "sheet", (img.shape[1], img.shape[0]),
                     target_w / max(qw, 1.0), confidence)


def _resize_to_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width or w == 0:
        return img
    scale = width / float(w)
    return cv2.resize(img, (width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_CUBIC)


def page_box(image: np.ndarray) -> Box:
    h, w = image.shape[:2]
    return Box(0, 0, float(w), float(h))
