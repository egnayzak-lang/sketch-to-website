"""Turn detected boxes into a nested grid, not a pile of absolute positions.

Each container (the page, and every card inside it) gets its own CSS grid. The
column and row boundaries are the places where the drawn boxes start and end,
so the generated page keeps the proportions of the sketch while staying real
flow layout: text wraps, the page reflows, nothing is pinned with `position:
absolute` and a pixel offset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from .classify import Element, root_elements
from .geometry import Box

Place = Tuple[int, int, int, int]  # column start, column end, row start, row end


@dataclass
class LayoutNode:
    id: int
    kind: str
    box: Box
    children: List["LayoutNode"] = field(default_factory=list)
    columns: List[float] = field(default_factory=list)   # relative widths
    rows: List[float] = field(default_factory=list)      # design pixels
    places: Dict[int, Place] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "box": self.box.to_list(),
            "columns": [round(c, 4) for c in self.columns],
            "rows": [round(r, 1) for r in self.rows],
            "places": {str(k): list(v) for k, v in self.places.items()},
            "children": [c.to_dict() for c in self.children],
        }


def build_layout(elements: List[Element], page: Box, design_scale: float, cfg=None) -> LayoutNode:
    by_id = {e.id: e for e in elements}

    def node_for(element: Element) -> LayoutNode:
        children = [node_for(by_id[c]) for c in element.children
                    if c in by_id and not by_id[c].absorbed]
        node = LayoutNode(element.id, element.kind, element.box, children)
        _fill_grid(node, design_scale, cfg)
        return node

    root = LayoutNode(-1, "page", page,
                      [node_for(e) for e in root_elements(elements) if not e.absorbed])
    _fill_grid(root, design_scale, cfg)
    return root


def _fill_grid(node: LayoutNode, scale: float, cfg) -> None:
    if not node.children:
        return
    width = max(node.box.w, 1.0)
    height = max(node.box.h, 1.0)
    tol_x = max(0.012, 8.0 / width)
    tol_y = max(0.012, 8.0 / height)

    x_intervals = []
    y_intervals = []
    for child in node.children:
        box = child.box
        x0 = min(max((box.x0 - node.box.x0) / width, 0.0), 1.0)
        x1 = min(max((box.x1 - node.box.x0) / width, 0.0), 1.0)
        y0 = min(max((box.y0 - node.box.y0) / height, 0.0), 1.0)
        y1 = min(max((box.y1 - node.box.y0) / height, 0.0), 1.0)
        # An element drawn slightly outside its container still gets a real
        # cell: squeeze it back inside rather than collapsing it to a line.
        if x1 - x0 < 0.02:
            x1 = min(1.0, x0 + 0.02)
            x0 = max(0.0, x1 - 0.02)
        if y1 - y0 < 0.02:
            y1 = min(1.0, y0 + 0.02)
            y0 = max(0.0, y1 - 0.02)
        x_intervals.append((x0, x1))
        y_intervals.append((y0, y1))

    edges_x, spans_x = _tracks(x_intervals, tol_x)
    edges_y, spans_y = _tracks(y_intervals, tol_y)

    node.columns = [max(edges_x[i + 1] - edges_x[i], 0.01) for i in range(len(edges_x) - 1)]
    min_row = float(getattr(cfg.render, "min_element_px", 18)) if cfg is not None else 18.0
    node.rows = [max((edges_y[i + 1] - edges_y[i]) * height * scale, min_row)
                 for i in range(len(edges_y) - 1)]
    places = [(sx[0], sx[1], sy[0], sy[1]) for sx, sy in zip(spans_x, spans_y)]
    _separate(node, places)
    for child, place in zip(node.children, places):
        node.places[child.id] = place


def _separate(node: LayoutNode, places: List[Place]) -> None:
    """No two elements may share a cell.

    Hand-drawn boxes overlap a little, and a heading that overlaps the text
    under it would be drawn on top of it. Pushing the later element down to the
    next free row keeps both readable and keeps the order of the sketch.
    """
    rows = len(node.rows)
    order = sorted(range(len(places)), key=lambda i: (places[i][2], places[i][0]))
    placed: List[Place] = []
    for index in order:
        c0, c1, r0, r1 = places[index]
        moved, guard = True, 0
        while moved and guard < 12:
            moved = False
            guard += 1
            for pc0, pc1, pr0, pr1 in placed:
                if c1 <= pc0 or pc1 <= c0:
                    continue
                if r1 <= pr0 or pr1 <= r0:
                    continue
                r0, r1 = pr1, pr1 + max(1, r1 - r0)
                moved = True
        r1 = min(r1, max(rows, 1))
        r0 = min(r0, max(r1 - 1, 0))
        places[index] = (c0, c1, r0, r1)
        placed.append((c0, c1, r0, r1))


def _tracks(intervals: Sequence[Tuple[float, float]], tol: float):
    """Cluster interval endpoints into shared edges, then say which tracks each
    interval covers."""
    values = sorted({round(v, 5) for pair in intervals for v in pair})
    if len(values) == 1:
        return [0.0, 1.0], [(0, 1) for _ in intervals]

    centers: List[float] = []
    group = [values[0]]
    for value in values[1:]:
        if value - group[-1] <= tol:
            group.append(value)
        else:
            centers.append(sum(group) / len(group))
            group = [value]
    centers.append(sum(group) / len(group))

    def nearest(value: float) -> int:
        return min(range(len(centers)), key=lambda i: abs(centers[i] - value))

    spans = []
    for start, end in intervals:
        i, j = nearest(start), nearest(end)
        if j <= i:
            j = min(len(centers) - 1, i + 1)
            if j <= i:
                i = max(0, j - 1)
        spans.append((i, j))

    used = sorted({i for span in spans for i in span})
    remap = {old: new for new, old in enumerate(used)}
    edges = [centers[old] for old in used]
    if edges[0] > 0.0:
        edges.insert(0, 0.0)
        remap = {k: v + 1 for k, v in remap.items()}
    if edges[-1] < 1.0:
        edges.append(1.0)
    spans = [(remap[i], remap[j]) for i, j in spans]
    return edges, spans
