import numpy as np

from sketch2web.geometry import Box, cluster_1d, order_quad, quad_side_lengths


def test_box_math():
    a = Box(0, 0, 10, 10)
    b = Box(5, 5, 15, 15)
    assert a.area == 100
    assert round(a.iou(b), 3) == 0.143
    assert a.intersect(b) == 25
    assert a.contains(Box(1, 1, 2, 2))
    assert not a.contains(b)


def test_union_and_expand():
    box = Box(10, 10, 20, 20).expand(5)
    assert box.to_list() == [5, 5, 25, 25]


def test_relative_to():
    outer = Box(100, 100, 200, 200)
    rel = Box(150, 150, 200, 200).relative_to(outer, 100, 100)
    assert rel.to_list() == [0.5, 0.5, 1.0, 1.0]


def test_quad_ordering():
    pts = np.float32([[100, 100], [10, 10], [10, 100], [100, 10]])
    ordered = order_quad(pts)
    assert ordered[0].tolist() == [10, 10]
    assert ordered[1].tolist() == [100, 10]
    assert ordered[2].tolist() == [100, 100]
    width, height = quad_side_lengths(pts)
    assert round(width) == 90 and round(height) == 90


def test_cluster_1d():
    assert len(cluster_1d([1, 2, 3, 50, 51], 3)) == 2
    assert cluster_1d([], 3) == []
