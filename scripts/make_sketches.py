"""Draw wireframe sketches programmatically, then photograph them.

These stand in for a page drawn with a pen on paper and shot with a phone.
Everything is synthesised: a wobbling ink stroke model, a paper texture, and an
optional "camera" pass that puts the sheet on a desk in perspective with a
shadow across it, blur, noise and JPEG loss. Each sketch is written together
with a ground-truth JSON (element kind and box in page pixels) so the pipeline
can be scored rather than eyeballed.

    python scripts/make_sketches.py --out data/sketches
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from PIL import features

try:  # Pillow with libraqm shapes Arabic itself; without it we shape by hand.
    import arabic_reshaper
    from bidi.algorithm import get_display
except Exception:  # pragma: no cover - optional dependency
    arabic_reshaper = None

    def get_display(text):  # type: ignore
        return text

HAS_RAQM = features.check("raqm")

PAGE_W = 1600
INK = (38, 32, 46)
PAPER = (247, 245, 240)
ARABIC_FONTS = [
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoKufiArabic-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
LATIN_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


@dataclass
class Item:
    kind: str
    box: Tuple[int, int, int, int]
    lines: int = 1
    label: str = ""
    words: int = 0
    style: str = "x"          # image placeholder style: x | scribble | icon


@dataclass
class Spec:
    name: str
    size: Tuple[int, int]
    direction: str = "ltr"
    items: List[Item] = field(default_factory=list)
    photo: dict = field(default_factory=dict)


# ----------------------------------------------------------------- drawing ---
def wobbly(draw: ImageDraw.ImageDraw, p0, p1, rng: random.Random, width=3, amp=1.3, step=9):
    """A hand-drawn stroke: straight line broken into jittered segments."""
    x0, y0 = p0
    x1, y1 = p1
    length = math.hypot(x1 - x0, y1 - y0)
    n = max(2, int(length / step))
    pts = []
    for i in range(n + 1):
        t = i / n
        x = x0 + (x1 - x0) * t
        y = y0 + (y1 - y0) * t
        if 0 < i < n:
            x += rng.uniform(-amp, amp)
            y += rng.uniform(-amp, amp)
        pts.append((x, y))
    draw.line(pts, fill=INK, width=width, joint="curve")


def wobbly_rect(draw, box, rng, width=3, amp=1.4, overshoot=3):
    x0, y0, x1, y1 = box
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    for i in range(4):
        a, b = corners[i], corners[i + 1]
        # pen overshoots the corner a little
        ax = a[0] + rng.uniform(-overshoot, overshoot)
        ay = a[1] + rng.uniform(-overshoot, overshoot)
        bx = b[0] + rng.uniform(-overshoot, overshoot)
        by = b[1] + rng.uniform(-overshoot, overshoot)
        wobbly(draw, (ax, ay), (bx, by), rng, width=width, amp=amp)


def text_line(draw, box, rng, words=None, width=3, height_ratio=0.62):
    """Greeked handwriting: word-sized squiggles along the baseline."""
    x0, y0, x1, y1 = box
    h = max(8, y1 - y0)
    baseline = y1 - h * 0.12
    char = h * 0.40
    gap = h * 0.34
    x = x0 + rng.uniform(0, 3)
    drawn = 0
    target = words if words is not None else 99
    while x < x1 - char * 2 and drawn < target:
        n_chars = rng.randint(3, 8)
        w = n_chars * char * rng.uniform(0.75, 1.0)
        w = min(w, x1 - x)
        if w < char * 1.6:
            break
        pts = []
        steps = max(3, int(w / 5))
        phase = rng.uniform(0, 6.28)
        for i in range(steps + 1):
            t = i / steps
            px = x + w * t
            py = baseline - h * 0.42 * (0.45 + 0.55 * abs(math.sin(phase + t * rng.uniform(2.2, 3.6))))
            py += rng.uniform(-0.06, 0.06) * h
            pts.append((px, py))
        draw.line(pts, fill=INK, width=width, joint="curve")
        # an ascender or descender now and then; every line starts with one,
        # the way a line starts with a capital letter
        if drawn == 0 or rng.random() < 0.45:
            ax = x + w * rng.uniform(0.15, 0.85)
            top = baseline - h * rng.uniform(0.75, 0.95)
            draw.line([(ax, baseline - h * 0.3), (ax + rng.uniform(-1, 1), top)], fill=INK, width=width)
        if rng.random() < 0.25:
            dx = x + w * rng.uniform(0.15, 0.85)
            draw.line([(dx, baseline), (dx + rng.uniform(-1, 1), baseline + h * rng.uniform(0.2, 0.35))],
                      fill=INK, width=width)
        x += w + gap
        drawn += 1


def draw_label(draw, box, text, font_path, size, rng, align="left", shaped=False):
    try:
        font = ImageFont.truetype(font_path, size)
    except Exception:
        font = ImageFont.load_default()
    kwargs = {}
    if shaped and not HAS_RAQM and arabic_reshaper is not None:
        text = get_display(arabic_reshaper.reshape(text))
    if shaped and HAS_RAQM:
        kwargs = {"direction": "rtl", "language": "ar"}
    x0, y0, x1, y1 = box
    bbox = draw.textbbox((0, 0), text, font=font, **kwargs)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if align == "right":
        x = x1 - tw
    elif align == "center":
        x = x0 + (x1 - x0 - tw) / 2
    else:
        x = x0
    y = y0 + (y1 - y0 - th) / 2 - bbox[1]
    draw.text((x + rng.uniform(-1, 1), y + rng.uniform(-1, 1)), text, font=font, fill=INK, **kwargs)


def image_mark(draw, box, rng, style="x"):
    x0, y0, x1, y1 = box
    if style == "x":
        wobbly(draw, (x0 + 8, y0 + 8), (x1 - 8, y1 - 8), rng, amp=2.0)
        wobbly(draw, (x1 - 8, y0 + 8), (x0 + 8, y1 - 8), rng, amp=2.0)
    elif style == "scribble":
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rx, ry = (x1 - x0) * 0.32, (y1 - y0) * 0.28
        pts = []
        for i in range(70):
            t = i / 69 * 6.28 * 2.2
            pts.append((cx + rx * math.cos(t) * (1 - i / 110) + rng.uniform(-4, 4),
                        cy + ry * math.sin(t) * (1 - i / 110) + rng.uniform(-4, 4)))
        draw.line(pts, fill=INK, width=3, joint="curve")
    else:  # icon: a mountain and a sun, the usual picture mark
        base = y1 - 10
        wobbly(draw, (x0 + 12, base), (x0 + (x1 - x0) * 0.38, y0 + (y1 - y0) * 0.35), rng, amp=2)
        wobbly(draw, (x0 + (x1 - x0) * 0.38, y0 + (y1 - y0) * 0.35), (x0 + (x1 - x0) * 0.62, base), rng, amp=2)
        wobbly(draw, (x0 + (x1 - x0) * 0.5, base), (x1 - 14, y0 + (y1 - y0) * 0.25), rng, amp=2)
        wobbly(draw, (x1 - 14, y0 + (y1 - y0) * 0.25), (x1 - 10, base), rng, amp=2)
        cx, cy, r = x1 - (x1 - x0) * 0.2, y0 + (y1 - y0) * 0.22, (y1 - y0) * 0.07
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=INK, width=3)


def render_page(spec: Spec, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    w, h = spec.size
    paper = np.full((h, w, 3), PAPER, np.uint8)
    noise = np.random.RandomState(seed).normal(0, 2.2, (h, w, 1)).repeat(3, axis=2)
    paper = np.clip(paper.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(paper)
    draw = ImageDraw.Draw(img)
    arabic = spec.direction == "rtl"

    for item in spec.items:
        x0, y0, x1, y1 = item.box
        if item.kind == "divider":
            wobbly(draw, (x0, (y0 + y1) // 2), (x1, (y0 + y1) // 2), rng, amp=1.0)
        elif item.kind == "image":
            wobbly_rect(draw, item.box, rng)
            image_mark(draw, item.box, rng, item.style)
        elif item.kind in ("button", "input", "card", "box"):
            wobbly_rect(draw, item.box, rng)
            if item.label:
                font = ARABIC_FONTS[0] if arabic else LATIN_FONTS[0]
                draw_label(draw, (x0 + 12, y0 + 6, x1 - 12, y1 - 6), item.label, font,
                           max(14, int((y1 - y0) * 0.42)), rng,
                           align="center" if item.kind == "button" else "left", shaped=arabic)
            elif item.lines:
                for i in range(item.lines):
                    lh = (y1 - y0) / (item.lines + 0.6)
                    top = y0 + lh * (0.35 + i)
                    text_line(draw, (x0 + 14, top, x1 - 14, top + lh * 0.7), rng)
        elif item.kind in ("title", "heading", "subtitle", "text", "nav", "footer", "logo"):
            if item.label:
                font = ARABIC_FONTS[0] if arabic else LATIN_FONTS[0]
                size = int((y1 - y0) * 0.62) if item.lines == 1 else int((y1 - y0) / item.lines * 0.72)
                if item.kind == "nav":
                    # several short items spread across the box
                    n = max(2, len(item.label.split("|")))
                    parts = item.label.split("|")
                    span = (x1 - x0) / n
                    for i, part in enumerate(parts):
                        cell = (x0 + i * span, y0, x0 + (i + 1) * span - span * 0.25, y1)
                        draw_label(draw, cell, part, font, max(13, size), rng,
                                   align="right" if arabic else "left", shaped=arabic)
                else:
                    draw_label(draw, item.box, item.label, font, max(13, size), rng,
                               align="right" if arabic else "left", shaped=arabic)
            else:
                lh = (y1 - y0) / max(1, item.lines)
                for i in range(item.lines):
                    top = y0 + lh * i
                    text_line(draw, (x0, top + lh * 0.15, x1, top + lh * 0.85), rng,
                              words=item.words or None)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def photograph(page: np.ndarray, seed: int, *, tilt=0.05, shadow=0.45, blur=1.1,
               noise=5.0, contrast=0.8, jpeg=72, margin=0.12) -> tuple[np.ndarray, list]:
    """Put the sheet on a desk, in perspective, badly lit."""
    rng = random.Random(seed)
    ph, pw = page.shape[:2]
    scale = 1.15
    canvas_w = int(pw * scale * (1 + 2 * margin))
    canvas_h = int(ph * scale * (1 + 2 * margin))
    desk = np.zeros((canvas_h, canvas_w, 3), np.uint8)
    desk[:] = (72, 66, 60)
    grain = np.random.RandomState(seed + 1).normal(0, 6, (canvas_h, canvas_w, 1)).repeat(3, axis=2)
    desk = np.clip(desk + grain, 0, 255).astype(np.uint8)

    mx, my = canvas_w * margin, canvas_h * margin
    jitter = lambda: rng.uniform(-tilt, tilt)  # noqa: E731
    dst = np.float32([
        [mx + jitter() * canvas_w, my + jitter() * canvas_h],
        [canvas_w - mx + jitter() * canvas_w, my + jitter() * canvas_h],
        [canvas_w - mx + jitter() * canvas_w, canvas_h - my + jitter() * canvas_h],
        [mx + jitter() * canvas_w, canvas_h - my + jitter() * canvas_h],
    ])
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, matrix, (canvas_w, canvas_h), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), matrix, (canvas_w, canvas_h))

    # soft drop shadow under the sheet
    shadow_layer = cv2.GaussianBlur(mask, (0, 0), 25).astype(np.float32) / 255.0
    desk = (desk.astype(np.float32) * (1 - 0.55 * shadow_layer[..., None])).astype(np.uint8)
    scene = desk.copy()
    scene[mask > 0] = warped[mask > 0]

    # uneven light: a diagonal gradient plus one dark band across the page
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    grad = 1.0 - shadow * (0.55 * (xx / canvas_w) + 0.45 * (yy / canvas_h))
    band = 1.0 - shadow * 0.55 * np.exp(-((yy - canvas_h * 0.62) ** 2) / (2 * (canvas_h * 0.10) ** 2))
    light = np.clip(grad * band, 0.35, 1.0)[..., None]
    scene = np.clip(scene.astype(np.float32) * light, 0, 255)

    scene = np.clip(scene * contrast + 255 * (1 - contrast) * 0.45, 0, 255).astype(np.uint8)
    if blur > 0:
        scene = cv2.GaussianBlur(scene, (0, 0), blur)
    if noise > 0:
        scene = np.clip(scene.astype(np.float32) + np.random.RandomState(seed + 2).normal(0, noise, scene.shape),
                        0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", scene, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), dst.tolist()


# ------------------------------------------------------------------ layouts ---
def landing() -> Spec:
    items = [
        Item("logo", (90, 70, 300, 130), label="Logo"),
        Item("nav", (820, 78, 1510, 124), label="Home|Work|About|Contact"),
        Item("divider", (90, 150, 1510, 156)),
        Item("title", (90, 230, 940, 345), lines=1, words=4),
        Item("subtitle", (90, 370, 820, 470), lines=2, words=9),
        Item("button", (90, 520, 330, 590), label="Start"),
        Item("image", (940, 210, 1510, 610), style="x"),
        Item("heading", (90, 700, 700, 760), lines=1, words=4),
        Item("card", (90, 800, 560, 1090), lines=0),
        Item("image", (120, 830, 530, 970), style="icon"),
        Item("text", (120, 990, 530, 1060), lines=2, words=6),
        Item("card", (610, 800, 1080, 1090)),
        Item("image", (640, 830, 1050, 970), style="icon"),
        Item("text", (640, 990, 1050, 1060), lines=2, words=6),
        Item("card", (1130, 800, 1510, 1090)),
        Item("image", (1160, 830, 1480, 970), style="icon"),
        Item("text", (1160, 990, 1480, 1060), lines=2, words=5),
        Item("divider", (90, 1180, 1510, 1186)),
        Item("footer", (90, 1210, 700, 1260), lines=1, words=5),
    ]
    return Spec("landing", (1600, 1300), items=items,
                photo=dict(tilt=0.035, shadow=0.30, blur=0.8, noise=4, contrast=0.88, jpeg=82))


def dashboard() -> Spec:
    items = [
        Item("box", (60, 50, 1540, 120), lines=0),
        Item("logo", (90, 62, 260, 108), label="Panel"),
        Item("nav", (900, 66, 1500, 104), label="Home|Reports|Users|Settings"),
        Item("box", (60, 150, 380, 1150), lines=0),
        Item("text", (95, 190, 345, 235), lines=1, words=2),
        Item("text", (95, 260, 345, 300), lines=1, words=1),
        Item("text", (95, 325, 345, 365), lines=1, words=1),
        Item("text", (95, 390, 345, 430), lines=1, words=1),
        Item("text", (95, 455, 345, 495), lines=1, words=1),
        Item("card", (420, 160, 700, 330)),
        Item("heading", (440, 185, 680, 235), lines=1, words=2),
        Item("title", (440, 250, 620, 310), lines=1, words=1),
        Item("card", (720, 160, 1000, 330)),
        Item("heading", (740, 185, 980, 235), lines=1, words=2),
        Item("title", (740, 250, 920, 310), lines=1, words=1),
        Item("card", (1020, 160, 1500, 330)),
        Item("heading", (1040, 185, 1300, 235), lines=1, words=2),
        Item("title", (1040, 250, 1220, 310), lines=1, words=1),
        Item("card", (420, 370, 1000, 800)),
        Item("heading", (440, 395, 760, 445), lines=1, words=2),
        Item("image", (450, 470, 970, 770), style="scribble"),
        Item("card", (1020, 370, 1500, 800)),
        Item("heading", (1040, 395, 1300, 445), lines=1, words=2),
        Item("text", (1040, 480, 1480, 770), lines=6, words=4),
        Item("card", (420, 830, 1500, 1140)),
        Item("text", (450, 870, 1470, 910), lines=1, words=6),
        Item("divider", (450, 930, 1470, 935)),
        Item("text", (450, 960, 1470, 1000), lines=1, words=6),
        Item("divider", (450, 1020, 1470, 1025)),
        Item("text", (450, 1050, 1470, 1090), lines=1, words=6),
    ]
    return Spec("dashboard", (1600, 1200), items=items,
                photo=dict(tilt=0.04, shadow=0.28, blur=0.7, noise=3, contrast=0.9, jpeg=85))


def product() -> Spec:
    items = [
        Item("logo", (90, 70, 280, 130), label="Shop"),
        Item("nav", (760, 78, 1510, 124), label="Store|Deals|Cart"),
        Item("divider", (90, 155, 1510, 161)),
        Item("image", (90, 220, 780, 900), style="scribble"),
        Item("title", (840, 220, 1510, 310), lines=2, words=3),
        Item("subtitle", (840, 340, 1400, 390), lines=1, words=5),
        Item("heading", (840, 420, 1150, 480), lines=1, words=1),
        Item("text", (840, 510, 1500, 650), lines=3, words=9),
        Item("button", (840, 700, 1160, 770), label="Buy now"),
        Item("button", (1190, 700, 1400, 770), label="Save"),
        Item("divider", (840, 830, 1510, 836)),
        Item("text", (840, 870, 1500, 910), lines=1, words=7),
        Item("image", (90, 950, 300, 1110), style="x"),
        Item("image", (330, 950, 540, 1110), style="x"),
        Item("image", (570, 950, 780, 1110), style="x"),
        Item("card", (840, 950, 1510, 1110)),
        Item("text", (870, 975, 1480, 1015), lines=1, words=6),
        Item("text", (870, 1040, 1480, 1080), lines=1, words=6),
    ]
    return Spec("product", (1600, 1200), items=items,
                photo=dict(tilt=0.045, shadow=0.35, blur=0.9, noise=4, contrast=0.85, jpeg=80))


def arabic_rtl() -> Spec:
    items = [
        Item("logo", (1300, 70, 1510, 130), label="متجري"),
        Item("nav", (200, 78, 1240, 124), label="الرئيسية|المنتجات|من نحن|تواصل"),
        Item("divider", (90, 155, 1510, 161)),
        Item("title", (860, 215, 1510, 330), label="كل حاجة لمتجرك"),
        Item("subtitle", (860, 355, 1510, 445), label="أسعار مناسبة وتوصيل سريع لكل المحافظات"),
        Item("button", (1270, 495, 1510, 565), label="ابدأ الآن"),
        Item("image", (90, 200, 780, 600), style="x"),
        Item("card", (90, 680, 570, 960)),
        Item("image", (120, 710, 540, 850), style="icon"),
        Item("text", (120, 870, 540, 940), lines=2, words=6),
        Item("card", (610, 680, 1090, 960)),
        Item("image", (640, 710, 1060, 850), style="icon"),
        Item("text", (640, 870, 1060, 940), lines=2, words=6),
        Item("card", (1130, 680, 1510, 960)),
        Item("image", (1160, 710, 1480, 850), style="icon"),
        Item("text", (1160, 870, 1480, 940), lines=2, words=5),
        Item("footer", (900, 1030, 1510, 1080), label="كل الحقوق محفوظة"),
    ]
    return Spec("arabic_rtl", (1600, 1120), direction="rtl", items=items,
                photo=dict(tilt=0.035, shadow=0.3, blur=0.8, noise=4, contrast=0.88, jpeg=82))


def sparse() -> Spec:
    items = [
        Item("title", (300, 320, 1300, 430), lines=1, words=3),
        Item("text", (300, 480, 1250, 600), lines=3, words=10),
        Item("input", (300, 660, 900, 730), label=""),
        Item("button", (940, 660, 1200, 730), label="Send"),
        Item("divider", (300, 800, 1300, 806)),
        Item("footer", (300, 830, 900, 880), lines=1, words=4),
    ]
    return Spec("sparse", (1600, 1000), items=items,
                photo=dict(tilt=0.03, shadow=0.25, blur=0.6, noise=3, contrast=0.9, jpeg=85))


SPECS = {s.name: s for s in (landing(), dashboard(), product(), arabic_rtl(), sparse())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sketches")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    made = []
    for i, (name, spec) in enumerate(SPECS.items()):
        page = render_page(spec, args.seed + i)
        cv2.imwrite(str(out / f"{name}_page.png"), page)
        photo, quad = photograph(page, args.seed + 100 + i, **spec.photo)
        cv2.imwrite(str(out / f"{name}.png"), photo)
        gt = {
            "name": name,
            "page_size": list(spec.size),
            "direction": spec.direction,
            "paper_quad": quad,
            "photo": {"simulated": True, **spec.photo},
            "elements": [{"kind": it.kind, "box": list(it.box), "lines": it.lines,
                          "label": it.label} for it in spec.items],
        }
        (out / f"{name}.json").write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
        made.append((name, photo.shape))

    # one clean scan, no camera pass, to show the pipeline without rectification
    page = render_page(SPECS["landing"], args.seed + 55)
    scan = cv2.resize(page, (1200, int(page.shape[0] * 1200 / page.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "landing_scan.png"), scan)
    gt = json.loads((out / "landing.json").read_text(encoding="utf-8"))
    gt["name"] = "landing_scan"
    gt["photo"] = {"simulated": False, "note": "clean scan, no perspective"}
    gt["paper_quad"] = [[0, 0], [scan.shape[1], 0], [scan.shape[1], scan.shape[0]], [0, scan.shape[0]]]
    (out / "landing_scan.json").write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, shape in made:
        print(f"{name}: {shape[1]}x{shape[0]}")
    print(f"wrote {len(made) + 1} sketches to {out}")


if __name__ == "__main__":
    main()
