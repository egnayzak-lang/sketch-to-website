from sketch2web.config import Config
from sketch2web.pipeline import convert, rerender


def test_conversion_runs_end_to_end(sketch, cfg):
    result = convert(sketch, cfg)
    assert result.page_w > 0 and result.page_h > 0
    assert len(result.elements) >= 5
    assert result.html.startswith("<!doctype html>")
    assert result.overlay_png[:4] == b"\x89PNG"
    for stage in ("load", "rectify", "binarize", "segment", "classify", "layout", "html", "total"):
        assert stage in result.timings


def test_summary_is_json_ready(sketch, cfg):
    summary = convert(sketch, cfg).summary()
    assert summary["counts"]["elements"] >= 5
    assert summary["page"]["width"] == 1600
    assert isinstance(summary["elements"], list)


def _a_text_element(result):
    return next(e for e in result.elements
                if not e.absorbed and e.kind in ("title", "heading", "text", "subtitle"))


def test_labels_change_the_page(sketch, cfg):
    base = convert(sketch, cfg)
    target = _a_text_element(base)
    result = convert(sketch, cfg, labels={target.id: "عنوان مخصص"})
    assert "عنوان مخصص" in result.html


def test_rerender_keeps_the_layout(sketch, cfg):
    result = convert(sketch, cfg)
    target = _a_text_element(result)
    before = result.layout.to_dict()
    html = rerender(result, {target.id: "نص جديد"}, cfg)
    assert "نص جديد" in html
    assert result.layout.to_dict() == before


def test_a_blank_image_does_not_crash(cfg):
    import numpy as np

    blank = np.full((400, 500, 3), 250, np.uint8)
    result = convert(blank, cfg)
    assert result.html.startswith("<!doctype html>")
    assert len(result.elements) == 0


def test_garbage_input_is_rejected(cfg):
    import pytest

    with pytest.raises(ValueError):
        convert(b"not an image", cfg)
