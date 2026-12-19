from sketch2web.classify import Element
from sketch2web.config import Config
from sketch2web.content import (direction_for, nav_items, placeholder, resolve_language,
                                words_to_fit)
from sketch2web.geometry import Box


def _element(kind="text", lines=2, box=(0, 0, 400, 60), font=20.0):
    return Element(1, kind, Box(*box), lines=lines, font_px=font)


def test_arabic_is_the_default():
    cfg = Config()
    assert resolve_language(cfg, None) == "ar"
    assert direction_for("ar", cfg) == "rtl"


def test_labels_decide_the_language_when_auto():
    cfg = Config().with_overrides(["content.language=auto"])
    assert resolve_language(cfg, {1: "عنوان عربي"}) == "ar"
    assert resolve_language(cfg, {1: "English title"}) == "en"


def test_english_output():
    cfg = Config().with_overrides(["content.language=en"])
    text = placeholder(_element(), "en", 0.75, cfg)
    assert text and all(ord(ch) < 0x600 for ch in text)


def test_placeholder_respects_the_block_size():
    cfg = Config()
    small = placeholder(_element(box=(0, 0, 120, 24), lines=1, font=12), "ar", 0.75, cfg)
    large = placeholder(_element(box=(0, 0, 900, 200), lines=6, font=24), "ar", 0.75, cfg)
    assert len(small.split()) <= 4
    assert len(large.split()) > len(small.split())


def test_words_to_fit_grows_with_width():
    assert words_to_fit(600, 40, 18, 2) > words_to_fit(200, 40, 18, 2)


def test_nav_items():
    items = nav_items(_element("nav", lines=1), "ar")
    assert 3 <= len(items) <= 6


def test_direction_override():
    cfg = Config().with_overrides(["content.direction=ltr"])
    assert direction_for("ar", cfg) == "ltr"
