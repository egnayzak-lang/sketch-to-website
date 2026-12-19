import numpy as np

from sketch2web.page import find_sheet, load_image, rectify


def test_sheet_is_found_in_a_photo(photo, cfg):
    result = rectify(photo, cfg)
    assert result.method == "sheet"
    assert result.quad is not None
    assert result.image.shape[1] == cfg.page.target_width
    assert result.confidence > 0.2


def test_flat_image_falls_back_to_the_frame(sketch, cfg):
    result = rectify(sketch, cfg)
    assert result.method == "frame"
    assert result.quad is None
    assert result.image.shape[1] == cfg.page.target_width


def test_aspect_ratio_is_kept(sketch, cfg):
    result = rectify(sketch, cfg)
    height, width = result.image.shape[:2]
    assert abs((width / height) - (sketch.shape[1] / sketch.shape[0])) < 0.05


def test_load_image_from_bytes(sketch):
    import cv2

    ok, buffer = cv2.imencode(".png", sketch)
    assert ok
    assert load_image(buffer.tobytes()).shape == sketch.shape


def test_load_image_rejects_garbage():
    import pytest

    with pytest.raises(ValueError):
        load_image(b"not an image")
