import numpy as np

from sketch2web.ink import binarize, flatten_illumination, remove_specks, sauvola, to_gray


def test_binarize_finds_ink_under_a_shadow(cfg):
    from conftest import make_sketch

    plain = binarize(make_sketch(shadow=False), cfg)
    shadowed = binarize(make_sketch(shadow=True), cfg)
    assert shadowed.ink_fraction > 0.005
    assert abs(shadowed.ink_fraction - plain.ink_fraction) < 0.02


def test_illumination_flattening_evens_out_a_gradient():
    grad = np.tile(np.linspace(90, 230, 300, dtype=np.float32), (200, 1)).astype(np.uint8)
    flat = flatten_illumination(grad, 61)
    assert flat.std() < grad.std()


def test_sauvola_returns_a_binary_mask():
    gray = np.full((80, 80), 240, np.uint8)
    gray[38:42, 10:70] = 30          # a pen line across the page
    mask = sauvola(gray, 35, 0.2)
    assert set(np.unique(mask)).issubset({0, 255})
    assert mask[40, 40] == 255
    assert mask[5, 5] == 0


def test_specks_are_removed():
    mask = np.zeros((50, 50), np.uint8)
    mask[10:20, 10:20] = 255
    mask[40, 40] = 255
    cleaned = remove_specks(mask, min_area=10, max_area=10000)
    assert cleaned[40, 40] == 0
    assert cleaned[15, 15] == 255


def test_gray_conversion():
    assert to_gray(np.zeros((4, 4, 3), np.uint8)).shape == (4, 4)
