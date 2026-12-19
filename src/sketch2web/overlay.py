"""Draw what the pipeline found on top of the page it found it in."""

from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .classify import Element

COLORS = {
    "title": (200, 70, 20), "heading": (200, 110, 20), "subtitle": (170, 140, 30),
    "text": (90, 140, 40), "nav": (160, 60, 160), "logo": (120, 60, 200),
    "button": (40, 90, 220), "input": (40, 150, 200), "image": (30, 160, 190),
    "card": (150, 100, 40), "divider": (120, 120, 120), "footer": (90, 90, 90),
}


def draw(img: np.ndarray, elements: List[Element], scale: float = 1.0) -> np.ndarray:
    out = img.copy()
    thickness = max(2, int(round(2 * scale)))
    for element in elements:
        if element.absorbed:
            continue
        color = COLORS.get(element.kind, (60, 60, 60))
        p0 = (int(element.box.x0), int(element.box.y0))
        p1 = (int(element.box.x1), int(element.box.y1))
        cv2.rectangle(out, p0, p1, color, thickness)
        label = f"{element.id} {element.kind}"
        font_scale = max(0.42, 0.5 * scale)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = max(th + 4, p0[1] - 4)
        cv2.rectangle(out, (p0[0], ty - th - 4), (p0[0] + tw + 6, ty + 2), color, -1)
        cv2.putText(out, label, (p0[0] + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out
