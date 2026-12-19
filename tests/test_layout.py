from sketch2web.classify import classify
from sketch2web.geometry import Box
from sketch2web.ink import binarize
from sketch2web.layout import build_layout
from sketch2web.page import rectify
from sketch2web.segments import segment


def _layout(sketch, cfg):
    rectified = rectify(sketch, cfg)
    seg = segment(binarize(rectified.image, cfg).mask, cfg)
    height, width = rectified.image.shape[:2]
    elements = classify(seg, width, height, cfg)
    layout = build_layout(elements, Box(0, 0, width, height), 1200 / width, cfg)
    return layout, elements


def test_root_has_tracks(sketch, cfg):
    layout, _ = _layout(sketch, cfg)
    assert len(layout.columns) >= 2
    assert len(layout.rows) >= 3
    assert all(row > 0 for row in layout.rows)


def test_every_child_is_placed(sketch, cfg):
    layout, _ = _layout(sketch, cfg)
    for child in layout.children:
        assert child.id in layout.places


def test_places_stay_inside_the_grid(sketch, cfg):
    layout, _ = _layout(sketch, cfg)
    columns, rows = len(layout.columns), len(layout.rows)
    for c0, c1, r0, r1 in layout.places.values():
        assert 0 <= c0 < c1 <= columns
        assert 0 <= r0 < r1 <= rows


def test_no_two_elements_share_a_cell(sketch, cfg):
    layout, _ = _layout(sketch, cfg)
    places = list(layout.places.values())
    for i, (c0, c1, r0, r1) in enumerate(places):
        for c0b, c1b, r0b, r1b in places[i + 1:]:
            overlap_x = min(c1, c1b) - max(c0, c0b)
            overlap_y = min(r1, r1b) - max(r0, r0b)
            assert not (overlap_x > 0 and overlap_y > 0)


def test_layout_serialises(sketch, cfg):
    layout, _ = _layout(sketch, cfg)
    data = layout.to_dict()
    assert data["kind"] == "page"
    assert isinstance(data["children"], list)
