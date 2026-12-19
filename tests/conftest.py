"""Shared fixtures: a small sketch drawn in code, so tests need no files."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sketch2web.config import Config  # noqa: E402


def wobble_line(img, p0, p1, rng, width=2, amp=1.0):
    steps = max(2, int(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 8))
    pts = []
    for i in range(steps + 1):
        t = i / steps
        x = p0[0] + (p1[0] - p0[0]) * t + (rng.uniform(-amp, amp) if 0 < i < steps else 0)
        y = p0[1] + (p1[1] - p0[1]) * t + (rng.uniform(-amp, amp) if 0 < i < steps else 0)
        pts.append((int(x), int(y)))
    cv2.polylines(img, [np.array(pts, np.int32)], False, (40, 36, 44), width)


def wobble_rect(img, box, rng, width=2):
    x0, y0, x1, y1 = box
    wobble_line(img, (x0, y0), (x1, y0), rng, width)
    wobble_line(img, (x1, y0), (x1, y1), rng, width)
    wobble_line(img, (x1, y1), (x0, y1), rng, width)
    wobble_line(img, (x0, y1), (x0, y0), rng, width)


def squiggle(img, box, rng, words=3, width=2):
    x0, y0, x1, y1 = box
    h = max(8, y1 - y0)
    x = x0
    for _ in range(words):
        w = min(int(h * rng.uniform(2.2, 3.4)), x1 - x)
        if w < h:
            break
        pts = []
        for i in range(0, w, 3):
            pts.append((x + i, int(y1 - h * 0.35 - h * 0.3 * abs(np.sin(i / 7.0)))))
        cv2.polylines(img, [np.array(pts, np.int32)], False, (40, 36, 44), width)
        cv2.line(img, (x + 2, y1 - 2), (x + 2, y0 + 1), (40, 36, 44), width)
        x += w + int(h * 0.5)


def make_sketch(width=900, height=700, shadow=False, seed=3):
    rng = random.Random(seed)
    page = np.full((height, width, 3), 246, np.uint8)
    page = np.clip(page.astype(np.float32) + np.random.RandomState(seed).normal(0, 2, page.shape), 0, 255)
    page = page.astype(np.uint8)
    wobble_rect(page, (40, 30, 860, 90), rng)          # header band
    squiggle(page, (55, 45, 220, 75), rng, words=1)    # logo
    squiggle(page, (600, 45, 840, 75), rng, words=3)   # nav
    squiggle(page, (50, 130, 520, 190), rng, words=3)  # title
    squiggle(page, (50, 210, 480, 240), rng, words=4)  # paragraph line 1
    squiggle(page, (50, 245, 470, 275), rng, words=4)  # paragraph line 2
    wobble_rect(page, (50, 300, 230, 345), rng)        # button
    squiggle(page, (80, 312, 200, 336), rng, words=1)
    wobble_rect(page, (330, 130, 850, 430), rng)       # image placeholder
    cv2.line(page, (332, 132), (848, 428), (40, 36, 44), 2)
    cv2.line(page, (848, 132), (332, 428), (40, 36, 44), 2)
    wobble_rect(page, (50, 470, 850, 640), rng)        # card
    squiggle(page, (70, 500, 400, 530), rng, words=2)
    squiggle(page, (70, 550, 700, 580), rng, words=5)
    if shadow:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        light = 1.0 - 0.55 * (xx / width) - 0.25 * np.exp(-((yy - height * 0.6) ** 2) / (2 * (height * 0.15) ** 2))
        page = np.clip(page.astype(np.float32) * np.clip(light, 0.35, 1.0)[..., None], 0, 255).astype(np.uint8)
    return page


def photograph(page, seed=5):
    """Put the page on a desk in perspective, the way a phone photo looks."""
    ph, pw = page.shape[:2]
    canvas_w, canvas_h = int(pw * 1.35), int(ph * 1.35)
    desk = np.full((canvas_h, canvas_w, 3), 70, np.uint8)
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    dst = np.float32([[canvas_w * 0.10, canvas_h * 0.09], [canvas_w * 0.92, canvas_h * 0.12],
                      [canvas_w * 0.88, canvas_h * 0.93], [canvas_w * 0.07, canvas_h * 0.90]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, matrix, (canvas_w, canvas_h))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), matrix, (canvas_w, canvas_h))
    scene = desk.copy()
    scene[mask > 0] = warped[mask > 0]
    return scene, dst


@pytest.fixture()
def cfg():
    return Config()


@pytest.fixture()
def sketch():
    return make_sketch()


@pytest.fixture()
def photo():
    return photograph(make_sketch(shadow=True))[0]
