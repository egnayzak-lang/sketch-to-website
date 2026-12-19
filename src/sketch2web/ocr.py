"""Optional OCR for text blocks, using tesseract when it is installed.

Handwriting is not what tesseract is for, so this is off by default and the
model card says so. It is here because a sketch drawn with block letters on a
tablet scans well, and then reading the words beats inventing them.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from typing import List

import cv2
import numpy as np

from .classify import Element
from .config import Config


def available() -> bool:
    return shutil.which("tesseract") is not None


def read_lines(page: np.ndarray, elements: List[Element], cfg: Config) -> str:
    """Attach OCR text to text elements and return everything read, joined."""
    if not available():
        return ""
    found: List[str] = []
    for element in elements:
        if element.absorbed or element.kind in ("divider", "card", "image"):
            continue
        text = _read_box(page, element, cfg)
        if text:
            element.ocr_text = text
            found.append(text)
    return " ".join(found)


def _read_box(page: np.ndarray, element: Element, cfg: Config) -> str:
    x0, y0 = int(element.box.x0) - 3, int(element.box.y0) - 3
    x1, y1 = int(element.box.x1) + 3, int(element.box.y1) + 3
    h, w = page.shape[:2]
    crop = page[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if crop.size == 0:
        return ""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.copyMakeBorder(binary, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as handle:
        cv2.imwrite(handle.name, binary)
        try:
            result = subprocess.run(
                ["tesseract", handle.name, "stdout", "-l", cfg.content.ocr_lang, "--psm", "7"],
                capture_output=True, text=True, timeout=20)
        except Exception:
            return ""
    return " ".join(result.stdout.split())
