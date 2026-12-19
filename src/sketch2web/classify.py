"""Decide what each detected region is, then nest the regions.

The rules are explicit and ordered, because a rule you can read is a rule you
can argue with. A box with a cross in it is a picture. A small boxed region
with one short line inside is a button. A box with several lines is a card, and
whatever sits inside it becomes its children, which is what lets the generated
page have real nesting instead of one flat pile of divs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import Config
from .geometry import Box, median
from .segments import Paragraph, Rect, Segments

KINDS = ("title", "heading", "subtitle", "text", "nav", "logo", "button",
         "input", "image", "card", "divider", "footer")


@dataclass
class Element:
    id: int
    kind: str
    box: Box
    confidence: float = 1.0
    lines: int = 1
    font_px: float = 18.0
    text: str = ""
    items: List[str] = field(default_factory=list)
    children: List[int] = field(default_factory=list)
    parent: int = -1
    has_box: bool = False
    absorbed: bool = False
    source: str = "text"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "box": self.box.to_list(),
            "confidence": round(self.confidence, 2),
            "lines": self.lines,
            "font_px": round(self.font_px, 1),
            "text": self.text,
            "items": self.items,
            "children": self.children,
            "parent": self.parent,
            "has_box": self.has_box,
            "source": self.source,
        }


def classify(seg: Segments, page_w: float, page_h: float, cfg: Config) -> List[Element]:
    cfgc = cfg.classify
    body_h = median([p.line_height for p in seg.paragraphs], page_h * 0.03)
    body_h = max(body_h, 8.0)
    # Font size from the spacing of the lines, not from the height of the ink:
    # one tall ascender should not make a paragraph look like a heading.
    def line_px(p) -> float:
        return p.box.h / max(1, p.lines)

    body_line = median([line_px(p) for p in seg.paragraphs], body_h)
    body_line = max(body_line, 8.0)
    elements: List[Element] = []

    # ---- text blocks ---------------------------------------------------
    min_w = max(18.0, 0.015 * page_w)
    min_h = max(10.0, 0.008 * page_h)
    scored: List[tuple] = []
    for para in seg.paragraphs:
        if para.box.w < min_w or para.box.h < min_h:
            continue
        spacing = line_px(para)
        ratio = spacing / body_line
        # 0.76 with a 1.15 line height leaves ~12% slack, so the placeholder
        # text cannot overflow the block that was drawn for it.
        font = 0.76 * spacing
        width_frac = para.box.w / page_w
        in_footer = para.box.y0 > cfgc.footer_band * page_h
        if in_footer and ratio < cfgc.title_ratio:
            kind, conf = "footer", 0.7
        elif ratio >= cfgc.title_ratio:
            kind, conf = "heading", 0.75
        elif ratio >= cfgc.heading_ratio:
            kind, conf = "heading", 0.72
        elif ratio >= cfgc.subtitle_ratio and para.lines <= 3 and width_frac > 0.25:
            kind, conf = "subtitle", 0.65
        else:
            kind, conf = "text", 0.7
        element = Element(-1, kind, para.box, conf, para.lines, font, source="text")
        elements.append(element)
        scored.append((ratio, element))

    # One page, one title: the largest text block in the upper part wins.
    candidates = [(r, e) for r, e in scored if e.kind in ("heading", "subtitle", "text")
                  and e.box.y0 < 0.6 * page_h and e.box.w > 0.10 * page_w]
    if candidates:
        ratio, element = max(candidates, key=lambda pair: pair[0])
        if ratio >= cfgc.heading_ratio:
            element.kind = "title"
            element.confidence = 0.82

    _merge_nav(elements, page_w, page_h, cfg)
    _tag_logos(elements, page_w, page_h, cfg)

    # ---- boxes ---------------------------------------------------------
    for rect in seg.rects:
        inner = [p for p in seg.paragraphs
                 if rect.box.contains(p.box, margin=4) and p.box.area < 0.92 * rect.box.area]
        kind, conf = _classify_rect(rect, inner, page_w, page_h, body_h, cfg)
        elements.append(Element(-1, kind, rect.box, conf, max(1, len(inner)),
                                median([p.line_height for p in inner], body_h),
                                has_box=True, source="rect"))

    # ---- rules ---------------------------------------------------------
    for divider in seg.dividers:
        elements.append(Element(-1, "divider", divider, 0.75, 1, 2.0, source="divider"))

    elements = _drop_loose_unions(elements)
    elements = _drop_nested_text(elements)
    elements.sort(key=lambda e: (round(e.box.y0 / 8), e.box.x0))
    for index, element in enumerate(elements):
        element.id = index
    _build_tree(elements)
    return elements


def _drop_loose_unions(elements: List[Element]) -> List[Element]:
    """Two text blocks that cover the same ink are one block.

    Paragraph grouping can occasionally build a loose block that swallows a
    tighter one; the tighter box is the honest reading, so the loose one goes.
    """
    texts = [e for e in elements if e.source == "text" and not e.absorbed]
    drop = set()
    for outer in texts:
        for inner in texts:
            if outer is inner or id(outer) in drop:
                continue
            inter = outer.box.intersect(inner.box)
            if inter <= 0:
                continue
            smaller = min(outer.box.area, inner.box.area)
            if smaller <= 0:
                continue
            # Only a block that is really the same size as what it covers, and
            # has no more lines than it, can be a loose union worth dropping.
            if (inter / smaller > 0.75 and outer.box.area > 1.15 * inner.box.area
                    and inner.box.area >= 0.25 * outer.box.area
                    and outer.lines <= inner.lines):
                drop.add(id(outer))
                break
    return [e for e in elements if id(e) not in drop]


def _drop_nested_text(elements: List[Element]) -> List[Element]:
    """A single line sitting inside a multi-line block is part of that block."""
    texts = [e for e in elements if e.source == "text" and not e.absorbed]
    drop = set()
    for inner in texts:
        for outer in texts:
            if inner is outer or id(inner) in drop:
                continue
            inter = inner.box.intersect(outer.box)
            if inter <= 0:
                continue
            smaller = min(inner.box.area, outer.box.area)
            if smaller <= 0:
                continue
            if inter / smaller > 0.45 and inner.box.area < 0.8 * outer.box.area:
                drop.add(id(inner))
                break
    return [e for e in elements if id(e) not in drop]


def _classify_rect(rect: Rect, inner: List[Paragraph], page_w: float, page_h: float,
                   body_h: float, cfg: Config) -> tuple[str, float]:
    cfgc = cfg.classify
    box = rect.box
    h_frac = box.h / page_h
    w_frac = box.w / page_w
    area_frac = box.area / (page_w * page_h)

    inner_lines = sum(p.lines for p in inner)

    # A small box holding one short line is a button; a wide flat one is a field.
    if h_frac <= cfgc.button_max_height_frac and w_frac <= cfgc.button_max_width_frac and inner_lines <= 2:
        return "button", 0.80 if inner else 0.62
    if (h_frac <= cfgc.input_max_height_frac and cfgc.input_min_width_frac <= w_frac <= cfgc.input_max_width_frac
            and inner_lines <= 1):
        return "input", 0.72 if not inner else 0.6

    if rect.has_diagonals:
        return "image", 0.9
    if rect.density > cfg.segment.scribble_density and not inner:
        return "image", 0.7
    if inner_lines >= cfgc.card_min_lines:
        return "card", 0.8
    if inner:
        return "card", 0.6
    if area_frac >= cfgc.image_min_area_frac and cfgc.image_aspect[0] <= box.aspect <= cfgc.image_aspect[1]:
        return "image", 0.55
    return "card", 0.5


def _merge_nav(elements: List[Element], page_w: float, page_h: float, cfg: Config) -> None:
    """A row of short text items near the top is a navigation bar.

    The row is split at gaps much wider than its own spacing, which is what
    keeps a logo at the far edge out of the menu it sits next to.
    """
    cfgc = cfg.classify
    candidates = [e for e in elements
                  if e.source == "text" and e.box.y1 < cfgc.nav_band * page_h
                  and e.box.w < cfg.segment.nav_max_width_frac * page_w
                  and e.kind in ("text", "subtitle", "footer", "heading")]
    if len(candidates) < 2:
        return
    rows: List[List[Element]] = []
    for element in sorted(candidates, key=lambda e: e.box.x0):
        placed = False
        for row in rows:
            ref = row[0].box
            overlap = min(ref.y1, element.box.y1) - max(ref.y0, element.box.y0)
            if overlap > 0.5 * min(ref.h, element.box.h):
                row.append(element)
                placed = True
                break
        if not placed:
            rows.append([element])

    for row in rows:
        row.sort(key=lambda e: e.box.x0)
        heights = median([e.box.h for e in row], 16.0)
        gaps = [row[i + 1].box.x0 - row[i].box.x1 for i in range(len(row) - 1)]
        typical = median([g for g in gaps if g > 0], 0.0)
        limit = max(1.6 * typical, 2.5 * heights)
        clusters: List[List[Element]] = [[row[0]]]
        for i, gap in enumerate(gaps):
            if typical > 0 and gap > limit:
                clusters.append([])
            clusters[-1].append(row[i + 1])
        for cluster in clusters:
            if len(cluster) < cfg.segment.nav_min_items:
                continue
            box = cluster[0].box
            for element in cluster[1:]:
                box = box.union(element.box)
            if box.w < 0.12 * page_w or box.h > 0.075 * page_h:
                continue
            heights = [e.box.h for e in cluster]
            if max(heights) > 1.7 * min(heights):
                continue
            cluster[0].kind = "nav"
            cluster[0].box = box
            cluster[0].lines = 1
            cluster[0].confidence = 0.8
            cluster[0].font_px = median([e.font_px for e in cluster], 16.0)
            for element in cluster[1:]:
                element.absorbed = True


def _tag_logos(elements: List[Element], page_w: float, page_h: float, cfg: Config) -> None:
    for element in elements:
        if element.source != "text" or element.absorbed or element.kind == "nav":
            continue
        if element.box.y1 > cfg.classify.nav_band * page_h:
            continue
        near_left = element.box.x0 < 0.18 * page_w
        near_right = element.box.x1 > 0.82 * page_w
        if not (near_left or near_right) or element.box.w >= 0.2 * page_w or element.lines != 1:
            continue
        # A logo only makes sense next to a menu on the same row.
        shares_row_with_nav = any(
            other.kind == "nav"
            and min(other.box.y1, element.box.y1) - max(other.box.y0, element.box.y0) > 0.4 * element.box.h
            for other in elements if other is not element)
        if shares_row_with_nav:
            element.kind = "logo"


def _build_tree(elements: List[Element]) -> None:
    boxes = [e for e in elements if e.has_box and not e.absorbed]
    for element in elements:
        if element.has_box or element.absorbed:
            continue
        candidates = [b for b in boxes if b.id != element.id and b.box.contains(element.box, margin=12)]
        if not candidates:
            continue
        parent = min(candidates, key=lambda b: b.box.area)
        if parent.kind in ("button", "input", "image"):
            element.absorbed = True
            continue
        element.parent = parent.id
        parent.children.append(element.id)
    # boxes inside boxes
    for box in sorted(boxes, key=lambda e: e.box.area):
        candidates = [b for b in boxes if b.id != box.id and b.box.contains(box.box, margin=3)]
        if not candidates:
            continue
        parent = min(candidates, key=lambda b: b.box.area)
        box.parent = parent.id
        parent.children.append(box.id)


def root_elements(elements: List[Element]) -> List[Element]:
    return [e for e in elements if e.parent == -1 and not e.absorbed]


def by_id(elements: List[Element]) -> Dict[int, Element]:
    return {e.id: e for e in elements}
