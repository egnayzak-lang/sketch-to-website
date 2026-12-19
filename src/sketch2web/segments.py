"""Split the ink mask into the pieces a page is made of.

Three detectors run on the same binary mask:

* **structure** - strokes long enough to be a border or a rule, found by
  morphological opening with long thin kernels. Text never survives an opening
  that long, which is what separates a drawn box from the words inside it.
* **rectangles** - closed outlines assembled from those structure strokes.
* **text** - everything else, grouped into lines by proximity, then into
  paragraphs by alignment.

A box that has diagonals drawn inside it (a cross, the usual "image goes here"
mark) is flagged, because that changes what the box means.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import cv2
import numpy as np

from .config import Config
from .geometry import Box, median


@dataclass
class Rect:
    box: Box
    has_diagonals: bool = False
    density: float = 0.0
    inner_lines: int = 0


@dataclass
class TextLine:
    box: Box
    n_parts: int = 1
    x_height: float = 0.0      # median height of the parts: a steadier size cue
    density: float = 0.0

    @property
    def height(self) -> float:
        return self.box.h


@dataclass
class Paragraph:
    box: Box
    lines: int
    line_height: float
    x_height: float = 0.0
    density: float = 0.0
    line_boxes: List[Box] = field(default_factory=list)


@dataclass
class Segments:
    rects: List[Rect]
    dividers: List[Box]
    paragraphs: List[Paragraph]
    lines: List[TextLine]
    structure: np.ndarray
    text_mask: np.ndarray
    diagonals: np.ndarray


def structure_masks(mask: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strokes long enough to be a rule or a box side.

    Two lengths are used on purpose. The long one finds dividers: text cannot
    survive an opening that wide, so whatever is left is a drawn rule. The short
    one finds box sides, which are often shorter than a divider, and is then
    validated by how much of the outline is actually inked.
    """
    h, w = mask.shape[:2]
    long_len = max(cfg.segment.struct_kernel_min, int(cfg.segment.struct_kernel_frac * w))
    short_len = max(12, int(cfg.segment.struct_kernel_short_frac * w))
    # Kernels are one pixel wide: a pen stroke that is only two or three pixels
    # across would otherwise fail a thicker kernel and the box side would vanish.
    horiz = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (long_len, 1)))
    vert = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, long_len)))
    horiz = cv2.dilate(horiz, np.ones((3, 1), np.uint8))
    vert = cv2.dilate(vert, np.ones((1, 3), np.uint8))
    horiz = _keep_thin(horiz, cfg.segment.line_thickness_max * 2, min_width=int(long_len * 0.7))
    vert = _keep_thin(vert, cfg.segment.line_thickness_max * 2, min_height=int(long_len * 0.7))
    short = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (short_len, 1)))
    short_v = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, short_len)))
    structure = cv2.bitwise_or(cv2.dilate(short, np.ones((3, 1), np.uint8)),
                               cv2.dilate(short_v, np.ones((1, 3), np.uint8)))
    structure = cv2.dilate(structure, np.ones((cfg.segment.rect_dilate, cfg.segment.rect_dilate), np.uint8))
    return horiz, vert, structure


def _keep_thin(binary: np.ndarray, max_thickness: int, min_width: int = 0, min_height: int = 0) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(binary)
    for label in range(1, count):
        x, y, w, h, _ = stats[label]
        if w < min_width or h < min_height:
            continue
        if w >= h and h > max_thickness:
            continue
        if h > w and w > max_thickness:
            continue
        out[labels == label] = 255
    return out


def find_diagonals(mask: np.ndarray, box: Box, cfg: Config) -> tuple[bool, float]:
    """Is there a long diagonal stroke inside this box (an X or a hatch)?"""
    x0, y0 = int(box.x0), int(box.y0)
    x1, y1 = int(box.x1), int(box.y1)
    h, w = mask.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return False, 0.0
    roi = mask[y0:y1, x0:x1]
    min_len = cfg.segment.diagonal_frac * min(roi.shape[:2])
    lines = cv2.HoughLinesP(roi, 1, np.pi / 180.0, threshold=30,
                            minLineLength=int(min_len), maxLineGap=8)
    if lines is None:
        return False, 0.0
    total = 0.0
    for line in np.asarray(lines).reshape(-1, 4):
        ax, ay, bx, by = (float(v) for v in line)
        dx, dy = bx - ax, by - ay
        angle = abs(np.degrees(np.arctan2(dy, dx)))
        angle = min(angle, 180 - angle)
        if cfg.segment.diagonal_angle[0] <= angle <= cfg.segment.diagonal_angle[1]:
            total += float(np.hypot(dx, dy))
    diag = float(np.hypot(roi.shape[0], roi.shape[1]))
    return total >= 0.75 * diag, total / max(diag, 1.0)


def find_rects(mask: np.ndarray, structure: np.ndarray, cfg: Config) -> List[Rect]:
    """Closed outlines in the structure mask, validated against the ink itself."""
    h, w = mask.shape[:2]
    page_area = float(h * w)
    contours, _ = cv2.findContours(structure, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found: List[Rect] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < cfg.segment.rect_min_area_frac * page_area or area > cfg.segment.rect_max_area_frac * page_area:
            continue
        peri = cv2.arcLength(contour, True)
        # A long thin box needs a finer tolerance than a square one: 3% of a
        # wide rectangle's perimeter is bigger than the box is tall.
        approx = None
        for eps_frac in (0.008, 0.015, 0.025, cfg.segment.rect_eps_frac, 0.05):
            candidate = cv2.approxPolyDP(contour, eps_frac * peri, True)
            if len(candidate) == 4 and cv2.isContourConvex(candidate):
                approx = candidate
                break
        if approx is None:
            continue
        box = Box.from_points(approx.reshape(4, 2))
        # The contour follows the dilated structure mask, so it sits a little
        # outside the ink. Pull it back by half the dilation.
        inset = float(cfg.segment.rect_dilate)
        box = Box(box.x0 + inset, box.y0 + inset, box.x1 - inset, box.y1 - inset)
        if box.w < 0.03 * w or box.h < 0.012 * h:
            continue
        if box.area > cfg.segment.rect_max_area_frac * page_area:
            continue
        coverage = _border_coverage(mask, box)
        if coverage < cfg.segment.rect_border_coverage:
            continue
        found.append(Rect(box=box))
    found = _dedupe(found)
    for rect in found:
        x0, y0, x1, y1 = int(rect.box.x0), int(rect.box.y0), int(rect.box.x1), int(rect.box.y1)
        roi = mask[max(0, y0):y1, max(0, x0):x1]
        rect.density = float((roi > 0).mean()) if roi.size else 0.0
        has_diag, ratio = find_diagonals(mask, rect.box, cfg)
        rect.has_diagonals = has_diag or ratio > 1.4
    # A box that holds another box is a container, not a picture: the marks
    # inside belong to the inner box, so a diagonal there must not turn the
    # card itself into an image placeholder.
    for rect in found:
        nested = any(other.box.area < 0.9 * rect.box.area and rect.box.contains(other.box, margin=6)
                     for other in found if other is not rect)
        if nested:
            rect.has_diagonals = False
    return found


def _border_coverage(mask: np.ndarray, box: Box, band: int = 7) -> float:
    """How much of the box's perimeter actually has ink on it.

    The strip is taken on both sides of the edge, because the candidate outline
    comes from a dilated mask and can sit a couple of pixels outside the pen.
    """
    h, w = mask.shape[:2]
    x0, y0 = max(0, int(box.x0)), max(0, int(box.y0))
    x1, y1 = min(w - 1, int(box.x1)), min(h - 1, int(box.y1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0
    sides = [
        mask[max(0, y0 - band):min(y0 + band, h), x0:x1 + 1],
        mask[max(0, y1 - band):min(y1 + band, h), x0:x1 + 1],
        mask[y0:y1 + 1, max(0, x0 - band):min(x0 + band, w)],
        mask[y0:y1 + 1, max(0, x1 - band):min(x1 + band, w)],
    ]
    hits = 0
    total = 0
    for side in sides:
        if side.size == 0:
            continue
        if side.shape[0] <= 2 * band:
            total += side.shape[1]
            hits += int((side > 0).any(axis=0).sum())
        else:
            total += side.shape[0]
            hits += int((side > 0).any(axis=1).sum())
    return hits / total if total else 0.0


def _dedupe(rects: Sequence[Rect]) -> List[Rect]:
    """One rectangle per outline: a stroked border shows up twice, as the outer
    and inner contour, and the inner copy is a few pixels smaller."""
    kept: List[Rect] = []
    for rect in sorted(rects, key=lambda r: r.box.area, reverse=True):
        duplicate = False
        for other in kept:
            if rect.box.iou(other.box) > 0.75:
                duplicate = True
                break
            if other.box.contains(rect.box, margin=2) and \
                    abs(other.box.x0 - rect.box.x0) < 14 and abs(other.box.y0 - rect.box.y0) < 14 and \
                    abs(other.box.x1 - rect.box.x1) < 14 and abs(other.box.y1 - rect.box.y1) < 14:
                duplicate = True
                break
        if not duplicate:
            kept.append(rect)
    return kept


def find_dividers(horiz: np.ndarray, rects: Sequence[Rect], cfg: Config) -> List[Box]:
    h, w = horiz.shape[:2]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(horiz, connectivity=8)
    out: List[Box] = []
    for label in range(1, count):
        x, y, bw, bh, _ = stats[label]
        if bw < cfg.segment.divider_min_width_frac * w:
            continue
        if bh > cfg.segment.divider_max_thickness_frac * h:
            continue
        box = Box(float(x), float(y), float(x + bw), float(y + bh))
        if box.y0 < 0.008 * h or box.y1 > 0.992 * h:
            continue
        if any(_on_rect_edge(box, rect.box) for rect in rects):
            continue
        out.append(box)
    return out


def _on_rect_edge(box: Box, rect: Box, tol: float = 14.0) -> bool:
    inside_x = box.x0 >= rect.x0 - tol and box.x1 <= rect.x1 + tol
    near_top = abs(box.y0 - rect.y0) <= tol
    near_bottom = abs(box.y1 - rect.y1) <= tol
    inside_y = box.y0 >= rect.y0 - tol and box.y1 <= rect.y1 + tol
    near_left = abs(box.x0 - rect.x0) <= tol
    near_right = abs(box.x1 - rect.x1) <= tol
    return (inside_x and (near_top or near_bottom)) or (inside_y and (near_left or near_right))


def text_components(text_mask: np.ndarray, cfg: Config) -> List[Box]:
    h, w = text_mask.shape[:2]
    max_area = cfg.ink.max_component_area_frac * h * w
    count, labels, stats, _ = cv2.connectedComponentsWithStats(text_mask, connectivity=8)
    boxes: List[Box] = []
    for label in range(1, count):
        x, y, bw, bh, area = stats[label]
        if area < cfg.ink.min_component_area or area > max_area:
            continue
        if bh > cfg.segment.max_line_height_frac * h:
            continue
        boxes.append(Box(float(x), float(y), float(x + bw), float(y + bh)))
    return boxes


def group_lines(boxes: List[Box], cfg: Config, borders: Sequence[Box] = ()) -> List[TextLine]:
    """Union parts that sit on the same baseline into text lines."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b.x0)
    parent = list(range(len(boxes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    # Boxes are sorted by x0, so once a box starts further right than this
    # line could possibly reach, nothing after it can belong to the line.
    tallest = max(b.h for b in boxes)
    reach = cfg.segment.text_gap_factor * tallest + 4
    for i, a in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            if b.x0 > a.x1 + reach:
                break
            gap = b.x0 - a.x1
            ref = min(a.h, b.h)
            if gap > cfg.segment.text_gap_factor * ref + 4:
                continue
            # Two words in different boxes are never one line, however close
            # they are: a drawn border between them is the boundary. Only a
            # border that is on this line's own row counts.
            if any(a.x1 - 3 <= edge.x0 <= b.x0 + 3 and edge.y0 - 6 <= a.cy <= edge.y1 + 6
                   for edge in borders):
                continue
            overlap = min(a.y1, b.y1) - max(a.y0, b.y0)
            if overlap <= 0:
                continue
            if overlap < cfg.segment.text_overlap_min * ref:
                continue
            if max(a.h, b.h) > 3.2 * max(ref, 1.0):
                continue
            union(i, j)

    groups: dict[int, List[Box]] = {}
    for idx, box in enumerate(boxes):
        groups.setdefault(find(idx), []).append(box)

    lines: List[TextLine] = []
    for members in groups.values():
        box = members[0]
        for other in members[1:]:
            box = box.union(other)
        lines.append(TextLine(box=box, n_parts=len(members),
                              x_height=median([m.h for m in members], box.h)))
    lines = _merge_strays(lines)
    return [ln for ln in lines if ln.box.w >= 6 and ln.box.h >= cfg.segment.min_line_height * 0.5]


def _merge_strays(lines: List[TextLine]) -> List[TextLine]:
    """Fold floating dots and diacritics into the line they belong to."""
    if len(lines) < 2:
        return lines
    ref = median([ln.box.h for ln in lines], 1.0)
    kept: List[TextLine] = []
    strays: List[TextLine] = []
    for ln in lines:
        (strays if ln.box.h < 0.45 * ref else kept).append(ln)
    for stray in strays:
        best, best_score = None, 0.0
        for ln in kept:
            dx = min(ln.box.x1, stray.box.x1) - max(ln.box.x0, stray.box.x0)
            dy = min(abs(stray.box.y1 - ln.box.y0), abs(stray.box.y0 - ln.box.y1))
            if dx > 0 and dy < 0.8 * ref:
                score = dx / max(stray.box.w, 1.0) + (1.0 - dy / max(0.8 * ref, 1.0))
                if score > best_score:
                    best, best_score = ln, score
        if best is None:
            kept.append(stray)
        else:
            best.box = best.box.union(stray.box)
            best.n_parts += stray.n_parts
    return kept


def group_paragraphs(lines: List[TextLine], cfg: Config) -> List[Paragraph]:
    """Merge lines that are stacked and aligned into text blocks."""
    if not lines:
        return []
    ordered = sorted(lines, key=lambda ln: (ln.box.y0, ln.box.x0))
    parent = list(range(len(ordered)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(ordered):
        for j in range(i + 1, len(ordered)):
            b = ordered[j]
            gap = b.box.y0 - a.box.y1
            if gap > cfg.segment.paragraph_gap_factor * max(a.box.h, b.box.h) + 2:
                continue
            if gap < -0.6 * min(a.box.h, b.box.h):
                continue
            overlap = min(a.box.x1, b.box.x1) - max(a.box.x0, b.box.x0)
            narrower = min(a.box.w, b.box.w)
            if narrower <= 0 or overlap / narrower < 0.55:
                continue
            if max(a.box.h, b.box.h) > 1.15 * min(a.box.h, b.box.h):
                continue
            aligned = (abs(a.box.x0 - b.box.x0) < cfg.segment.paragraph_align_px or
                       abs(a.box.x1 - b.box.x1) < cfg.segment.paragraph_align_px)
            if not aligned:
                continue
            ra, rb = find(i), find(j)
            if ra != rb:
                parent[rb] = ra

    groups: dict[int, List[TextLine]] = {}
    for idx, line in enumerate(ordered):
        groups.setdefault(find(idx), []).append(line)

    out: List[Paragraph] = []
    for members in groups.values():
        box = members[0].box
        for other in members[1:]:
            box = box.union(other.box)
        heights = [m.box.h for m in members]
        out.append(Paragraph(
            box=box,
            lines=len(members),
            line_height=median(heights, box.h),
            x_height=median([m.x_height or m.box.h for m in members], box.h),
            line_boxes=[m.box for m in members],
        ))
    return out


def segment(mask: np.ndarray, cfg: Config) -> Segments:
    """Run every detector on one ink mask."""
    horiz, vert, structure = structure_masks(mask, cfg)
    rects = find_rects(mask, structure, cfg)
    dividers = find_dividers(horiz, rects, cfg)

    # What is not text: box outlines, rules, and the inside of a picture box.
    structural = np.zeros_like(mask)
    border = max(4, int(round(cfg.segment.border_blank_px)))
    for rect in rects:
        cv2.rectangle(structural, (int(rect.box.x0), int(rect.box.y0)),
                      (int(rect.box.x1), int(rect.box.y1)), 255, thickness=border)
    for divider in dividers:
        x0, y0 = int(divider.x0), int(divider.y0)
        structural[max(0, y0 - 4):int(divider.y1) + 5, max(0, x0 - 4):int(divider.x1) + 5] = 255
    picture = np.zeros_like(mask)
    for rect in rects:
        if rect.has_diagonals:
            x0, y0 = max(0, int(rect.box.x0) + border), max(0, int(rect.box.y0) + border)
            x1, y1 = min(mask.shape[1], int(rect.box.x1) - border), min(mask.shape[0], int(rect.box.y1) - border)
            picture[y0:y1, x0:x1] = 255

    text_mask = cv2.bitwise_and(mask, cv2.bitwise_not(cv2.bitwise_or(structural, picture)))

    parts = text_components(text_mask, cfg)
    borders: List[Box] = []
    for rect in rects:
        borders.append(Box(rect.box.x0, rect.box.y0, rect.box.x0, rect.box.y1))
        borders.append(Box(rect.box.x1, rect.box.y0, rect.box.x1, rect.box.y1))
    lines = group_lines(parts, cfg, borders)
    paragraphs = group_paragraphs(lines, cfg)
    for rect in rects:
        rect.inner_lines = sum(1 for p in paragraphs if rect.box.contains(p.box, margin=4))

    return Segments(rects=rects, dividers=dividers, paragraphs=paragraphs,
                    lines=lines, structure=structure, text_mask=text_mask, diagonals=picture)
