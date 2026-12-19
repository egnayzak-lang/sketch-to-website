"""The whole conversion, in one place, with a clock on every stage."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

import cv2
import numpy as np

from . import content, overlay
from .classify import Element, classify
from .config import Config
from .geometry import Box
from .htmlgen import render_page, texts_for
from .ink import InkResult, binarize
from .layout import LayoutNode, build_layout
from .page import Rectified, load_image, page_box, rectify
from .segments import Segments, segment


@dataclass
class Conversion:
    html: str
    elements: List[Element]
    layout: LayoutNode
    page_w: int
    page_h: int
    scale: float
    rectified: Rectified
    ink: InkResult
    segments: Segments
    language: str
    direction: str
    texts: Dict[int, str]
    timings: Dict[str, float] = field(default_factory=dict)
    overlay_png: bytes = b""
    page_png: bytes = b""

    def summary(self) -> dict:
        return {
            "page": {"width": self.page_w, "height": self.page_h},
            "page_detection": {
                "method": self.rectified.method,
                "confidence": round(self.rectified.confidence, 3),
                "quad": None if self.rectified.quad is None else self.rectified.quad.tolist(),
            },
            "language": self.language,
            "direction": self.direction,
            "counts": {
                "elements": sum(1 for e in self.elements if not e.absorbed),
                "boxes": sum(1 for e in self.elements if e.has_box and not e.absorbed),
                "text_blocks": len(self.segments.paragraphs),
                "dividers": len(self.segments.dividers),
            },
            "timings_ms": {k: round(v, 1) for k, v in self.timings.items()},
            "elements": [e.to_dict() for e in self.elements if not e.absorbed],
        }


def convert(image: Union[bytes, str, np.ndarray], cfg: Optional[Config] = None,
            labels: Optional[Dict[int, str]] = None) -> Conversion:
    cfg = cfg or Config()
    timings: Dict[str, float] = {}

    def tick(name: str, started: float) -> float:
        now = time.perf_counter()
        timings[name] = (now - started) * 1000.0
        return now

    t = time.perf_counter()
    img = load_image(image)
    t = tick("load", t)

    rectified = rectify(img, cfg)
    t = tick("rectify", t)

    ink = binarize(rectified.image, cfg)
    t = tick("binarize", t)

    seg = segment(ink.mask, cfg)
    t = tick("segment", t)

    page_h, page_w = rectified.image.shape[:2]
    elements = classify(seg, page_w, page_h, cfg)
    t = tick("classify", t)

    scale = cfg.render.design_width / max(page_w, 1)
    layout = build_layout(elements, Box(0, 0, page_w, page_h), scale, cfg)
    t = tick("layout", t)

    ocr_text = ""
    if cfg.content.ocr:
        from .ocr import read_lines
        ocr_text = read_lines(rectified.image, elements, cfg)
    language = content.resolve_language(cfg, labels, ocr_text)
    direction = content.direction_for(language, cfg)
    texts = texts_for(elements, labels, language, scale, cfg)
    if cfg.content.ocr and ocr_text:
        _apply_ocr(elements, texts)
    t = tick("content", t)

    page_html = render_page(elements, layout, page_w, page_h, texts, language, direction, cfg)
    t = tick("html", t)

    overlay_png = _encode(overlay.draw(rectified.image, elements, scale=page_w / cfg.render.design_width))
    page_png = _encode(rectified.image)
    timings["total"] = sum(timings.values())

    return Conversion(html=page_html, elements=elements, layout=layout, page_w=page_w,
                      page_h=page_h, scale=scale, rectified=rectified, ink=ink, segments=seg,
                      language=language, direction=direction, texts=texts, timings=timings,
                      overlay_png=overlay_png, page_png=page_png)


def _apply_ocr(elements: List[Element], texts: Dict[int, str]) -> None:
    for element in elements:
        if element.absorbed:
            continue
        found = getattr(element, "ocr_text", "")
        if found:
            texts[element.id] = found


def _encode(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    return buffer.tobytes() if ok else b""


def rerender(conversion: Conversion, labels: Dict[int, str], cfg: Optional[Config] = None) -> str:
    """Regenerate the page with new labels, reusing everything else."""
    cfg = cfg or Config()
    language = content.resolve_language(cfg, labels, "")
    direction = content.direction_for(language, cfg)
    texts = texts_for(conversion.elements, labels, language, conversion.scale, cfg)
    conversion.texts = texts
    conversion.language = language
    conversion.direction = direction
    conversion.html = render_page(conversion.elements, conversion.layout, conversion.page_w,
                                  conversion.page_h, texts, language, direction, cfg)
    return conversion.html
