from sketch2web.classify import classify
from sketch2web.config import Config
from sketch2web.geometry import Box
from sketch2web.htmlgen import render_page, texts_for
from sketch2web.ink import binarize
from sketch2web.layout import build_layout
from sketch2web.page import rectify
from sketch2web.segments import segment


def _render(sketch, cfg, labels=None):
    rectified = rectify(sketch, cfg)
    seg = segment(binarize(rectified.image, cfg).mask, cfg)
    height, width = rectified.image.shape[:2]
    elements = classify(seg, width, height, cfg)
    scale = cfg.render.design_width / width
    layout = build_layout(elements, Box(0, 0, width, height), scale, cfg)
    texts = texts_for(elements, labels, "ar", scale, cfg)
    return render_page(elements, layout, width, height, texts, "ar", "rtl", cfg), elements


def test_page_is_self_contained(sketch, cfg):
    html, _ = _render(sketch, cfg)
    assert html.startswith("<!doctype html>")
    assert "http://" not in html and "https://" not in html
    assert "<style>" in html


def test_direction_is_rtl_for_arabic(sketch, cfg):
    html, _ = _render(sketch, cfg)
    assert 'dir="rtl"' in html and 'lang="ar"' in html


def test_every_element_has_a_data_attribute(sketch, cfg):
    html, elements = _render(sketch, cfg)
    for element in elements:
        if element.absorbed:
            continue
        assert f'data-el="{element.id}"' in html


def test_labels_are_escaped(sketch, cfg):
    _, elements = _render(sketch, cfg)
    target = next(e for e in elements if not e.absorbed and e.kind in ("title", "heading", "text"))
    html, _ = _render(sketch, cfg, labels={target.id: "<script>alert(1)</script>"})
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_english_page_is_ltr(sketch, cfg):
    rectified = rectify(sketch, cfg)
    seg = segment(binarize(rectified.image, cfg).mask, cfg)
    height, width = rectified.image.shape[:2]
    elements = classify(seg, width, height, cfg)
    layout = build_layout(elements, Box(0, 0, width, height), 0.75, cfg)
    texts = texts_for(elements, None, "en", 0.75, cfg)
    html = render_page(elements, layout, width, height, texts, "en", "ltr", cfg)
    assert 'dir="ltr"' in html and 'lang="en"' in html
