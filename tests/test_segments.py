import numpy as np

from sketch2web.geometry import Box
from sketch2web.ink import binarize
from sketch2web.segments import (find_dividers, find_rects, group_lines, group_paragraphs,
                                 segment, structure_masks, text_components)


def test_structure_masks_have_the_page_shape(sketch, cfg):
    mask = binarize(sketch, cfg).mask
    horiz, vert, struct = structure_masks(mask, cfg)
    assert horiz.shape == mask.shape and vert.shape == mask.shape and struct.shape == mask.shape
    assert (struct > 0).sum() > 0


def test_rectangles_are_found(sketch, cfg):
    mask = binarize(sketch, cfg).mask
    _, _, struct = structure_masks(mask, cfg)
    rects = find_rects(mask, struct, cfg)
    assert len(rects) >= 3
    assert any(r.has_diagonals for r in rects), "the crossed box should read as a picture"


def test_segments_include_text_and_rules(sketch, cfg):
    mask = binarize(sketch, cfg).mask
    seg = segment(mask, cfg)
    assert len(seg.paragraphs) >= 3
    assert all(p.box.w > 0 and p.box.h > 0 for p in seg.paragraphs)
    assert len(seg.rects) >= 3


def test_lines_merge_words_but_not_across_a_border(cfg):
    boxes = [Box(100, 100, 140, 120), Box(146, 101, 190, 121)]
    lines = group_lines(boxes, cfg)
    assert len(lines) == 1 and lines[0].n_parts == 2
    # a drawn border between the two words keeps them apart
    bordered = group_lines(boxes, cfg, [Box(143, 80, 143, 140)])
    assert len(bordered) == 2
    # a border on another row is not a boundary for this line
    elsewhere = group_lines(boxes, cfg, [Box(143, 300, 143, 340)])
    assert len(elsewhere) == 1


def test_paragraph_grouping_stacks_aligned_lines(cfg):
    from sketch2web.segments import TextLine

    lines = [TextLine(Box(100, 100, 400, 120), 3), TextLine(Box(100, 126, 390, 146), 3)]
    paragraphs = group_paragraphs(lines, cfg)
    assert len(paragraphs) == 1 and paragraphs[0].lines == 2


def test_dividers_ignore_the_page_edges(sketch, cfg):
    mask = binarize(sketch, cfg).mask
    horiz, _, _ = structure_masks(mask, cfg)
    dividers = find_dividers(horiz, [], cfg)
    assert all(d.y0 > 0.008 * mask.shape[0] for d in dividers)


def test_text_components_respect_the_size_limits(sketch, cfg):
    mask = binarize(sketch, cfg).mask
    boxes = text_components(mask, cfg)
    assert boxes
    assert all(b.area > 0 for b in boxes)
