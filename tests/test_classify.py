from sketch2web.classify import classify, root_elements
from sketch2web.ink import binarize
from sketch2web.page import rectify
from sketch2web.segments import segment


def _elements(sketch, cfg):
    rectified = rectify(sketch, cfg)
    mask = binarize(rectified.image, cfg).mask
    seg = segment(mask, cfg)
    height, width = rectified.image.shape[:2]
    return classify(seg, width, height, cfg), seg


def test_expected_kinds_are_present(sketch, cfg):
    elements, _ = _elements(sketch, cfg)
    kinds = {e.kind for e in elements if not e.absorbed}
    assert "button" in kinds
    assert "image" in kinds
    assert "card" in kinds
    assert kinds & {"title", "heading"}


def test_a_card_holds_its_children(sketch, cfg):
    elements, _ = _elements(sketch, cfg)
    cards = [e for e in elements if e.kind == "card" and e.children]
    assert cards, "the drawn card should contain the blocks inside it"
    by_id = {e.id: e for e in elements}
    for card in cards:
        for child in card.children:
            assert by_id[child].parent == card.id


def test_a_crossed_box_is_a_picture(sketch, cfg):
    elements, _ = _elements(sketch, cfg)
    images = [e for e in elements if e.kind == "image"]
    assert images
    assert all(not e.children for e in images)


def test_buttons_stay_small(sketch, cfg):
    elements, _ = _elements(sketch, cfg)
    for element in elements:
        if element.kind == "button":
            assert element.box.w < 0.34 * 900 * 1.1


def test_ids_are_unique_and_roots_are_unparented(sketch, cfg):
    elements, _ = _elements(sketch, cfg)
    ids = [e.id for e in elements]
    assert len(ids) == len(set(ids))
    assert all(e.parent == -1 for e in root_elements(elements))


def test_tiny_specks_are_dropped(sketch, cfg):
    elements, _ = _elements(sketch, cfg)
    assert all(e.box.w > 10 for e in elements if not e.absorbed)
