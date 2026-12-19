import shutil

import pytest

from sketch2web.render_check import CHROME, measure_html, screenshot

pytestmark = pytest.mark.skipif(shutil.which(CHROME) is None, reason="headless Chrome not installed")

SIMPLE = """<!doctype html><html><head><style>
body{margin:0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:0}
.a{height:100px;background:#eee}.b{height:100px;background:#ddd}
</style></head><body><main class="page" style="width:600px">
<div class="grid"><div class="a" data-el="1" data-kind="text"></div>
<div class="b" data-el="2" data-kind="card"></div></div></main></body></html>"""


def test_boxes_are_measured():
    measured = measure_html(SIMPLE, width=800, height=400)
    boxes = {b["id"]: b for b in measured["boxes"]}
    assert "1" in boxes and "2" in boxes
    assert boxes["1"]["x"] == 0 and round(boxes["1"]["w"]) == 300
    assert round(boxes["2"]["x"]) == 300
    assert measured["page_width"] == 600


def test_screenshot_is_written(tmp_path):
    target = tmp_path / "shot.png"
    assert screenshot(SIMPLE, target, width=800, height=400)
    assert target.exists() and target.stat().st_size > 1000
