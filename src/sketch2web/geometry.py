"""Small geometry helpers shared by every stage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np


@dataclass
class Box:
    """An axis-aligned rectangle in page pixels."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def h(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.w * self.h

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def aspect(self) -> float:
        return self.w / self.h if self.h > 1e-6 else 0.0

    def to_list(self) -> List[float]:
        return [round(self.x0, 1), round(self.y0, 1), round(self.x1, 1), round(self.y1, 1)]

    def clipped(self, width: float, height: float) -> "Box":
        return Box(
            min(max(self.x0, 0.0), width),
            min(max(self.y0, 0.0), height),
            min(max(self.x1, 0.0), width),
            min(max(self.y1, 0.0), height),
        )

    def intersect(self, other: "Box") -> float:
        x0 = max(self.x0, other.x0)
        y0 = max(self.y0, other.y0)
        x1 = min(self.x1, other.x1)
        y1 = min(self.y1, other.y1)
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)

    def iou(self, other: "Box") -> float:
        inter = self.intersect(other)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains(self, other: "Box", margin: float = 0.0) -> bool:
        return (
            other.x0 >= self.x0 - margin
            and other.y0 >= self.y0 - margin
            and other.x1 <= self.x1 + margin
            and other.y1 <= self.y1 + margin
        )

    def overlap_ratio(self, other: "Box") -> float:
        """Share of this box's area that also lies inside ``other``."""
        return self.intersect(other) / self.area if self.area > 0 else 0.0

    def union(self, other: "Box") -> "Box":
        return Box(
            min(self.x0, other.x0),
            min(self.y0, other.y0),
            max(self.x1, other.x1),
            max(self.y1, other.y1),
        )

    def expand(self, px: float, width: float | None = None, height: float | None = None) -> "Box":
        box = Box(self.x0 - px, self.y0 - px, self.x1 + px, self.y1 + px)
        if width is not None and height is not None:
            box = box.clipped(width, height)
        return box

    def pad_frac(self, fx: float, fy: float) -> "Box":
        dx, dy = self.w * fx, self.h * fy
        return Box(self.x0 - dx, self.y0 - dy, self.x1 + dx, self.y1 + dy)

    def relative_to(self, origin: "Box", width: float, height: float) -> "Box":
        """Express this box as fractions of ``origin`` (used by the layout grid)."""
        return Box(
            (self.x0 - origin.x0) / max(origin.w, 1e-6),
            (self.y0 - origin.y0) / max(origin.h, 1e-6),
            (self.x1 - origin.x0) / max(origin.w, 1e-6),
            (self.y1 - origin.y0) / max(origin.h, 1e-6),
        )

    @staticmethod
    def from_xywh(x: float, y: float, w: float, h: float) -> "Box":
        return Box(x, y, x + w, y + h)

    @staticmethod
    def from_points(points: Iterable[Sequence[float]]) -> "Box":
        pts = np.asarray(list(points), dtype=float).reshape(-1, 2)
        return Box(pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())


def order_quad(points: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(d)]
    ordered[3] = pts[np.argmax(d)]
    return ordered


def quad_side_lengths(quad: np.ndarray) -> Tuple[float, float]:
    """(width, height) of a quad, averaged over opposite sides."""
    q = order_quad(quad)
    top = float(np.linalg.norm(q[1] - q[0]))
    bottom = float(np.linalg.norm(q[2] - q[3]))
    left = float(np.linalg.norm(q[3] - q[0]))
    right = float(np.linalg.norm(q[2] - q[1]))
    return (top + bottom) / 2.0, (left + right) / 2.0


def quad_area(quad: np.ndarray) -> float:
    q = order_quad(quad)
    x, y = q[:, 0], q[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2.0)


def median(values: Sequence[float], default: float = 0.0) -> float:
    vals = [v for v in values if v is not None]
    return float(np.median(vals)) if vals else default


def cluster_1d(values: Sequence[float], tolerance: float) -> List[float]:
    """Cluster coordinates that are within ``tolerance`` and return cluster means."""
    if not values:
        return []
    ordered = sorted(values)
    clusters: List[List[float]] = [[ordered[0]]]
    for v in ordered[1:]:
        if v - clusters[-1][-1] <= tolerance:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [float(np.mean(c)) for c in clusters]
