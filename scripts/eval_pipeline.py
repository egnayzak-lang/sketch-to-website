"""Score the pipeline on the synthetic sketches and photograph the results.

For every sketch: run the real conversion, compare what was detected with the
ground truth the generator wrote, then open the generated page in headless
Chrome, measure where each element actually landed, and compare that with the
sketch too. Writes reports/evaluation.md, reports/evaluation.json and the
example images in examples/.

    python scripts/eval_pipeline.py --sketches data/sketches --out examples
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sketch2web.config import Config                      # noqa: E402
from sketch2web.geometry import Box, order_quad          # noqa: E402
from sketch2web.pipeline import convert                   # noqa: E402
from sketch2web.render_check import measure_html, screenshot  # noqa: E402

FAMILY = {
    "title": "heading", "heading": "heading",
    "text": "text", "subtitle": "text", "footer": "text",
    "nav": "nav", "logo": "nav",
    "button": "button", "input": "input", "image": "image",
    "card": "box", "box": "box", "divider": "rule",
}


def _affine_frame(gt_size, photo_size, page_size, trim: float):
    """Map ground-truth page pixels into the page space the pipeline used when
    no sheet was found (the whole photo, trimmed and scaled)."""
    gw, gh = gt_size
    pw, ph = photo_size
    dw, dh = page_size
    sx, sy = pw / gw, ph / gh
    kx = dw / (pw * (1 - 2 * trim))
    ky = dh / (ph * (1 - 2 * trim))
    ox, oy = pw * trim, ph * trim
    return np.array([[sx * kx, 0, -ox * kx], [0, sy * ky, -oy * ky], [0, 0, 1]], dtype=np.float64)


def gt_to_page(gt: dict, conversion, photo_shape, cfg: Config):
    """A matrix taking ground-truth page pixels into the pipeline's page."""
    gw, gh = gt["page_size"]
    pw, ph = conversion.page_w, conversion.page_h
    src = np.float32([[0, 0], [gw, 0], [gw, gh], [0, gh]])
    paper = np.float32(gt["paper_quad"])
    if conversion.rectified.method == "sheet" and conversion.rectified.quad is not None:
        dst_page = np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]])
        photo_to_page = cv2.getPerspectiveTransform(order_quad(paper), dst_page)
        corners = cv2.perspectiveTransform(paper.reshape(1, -1, 2), photo_to_page).reshape(4, 2)
        return cv2.getPerspectiveTransform(src, corners.astype(np.float32))
    return _affine_frame((gw, gh), (photo_shape[1], photo_shape[0]), (pw, ph), cfg.page.border_trim)


def transform_box(box: Box, matrix: np.ndarray) -> Box:
    pts = np.float32([[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]])
    moved = cv2.perspectiveTransform(pts.reshape(1, -1, 2), matrix).reshape(4, 2)
    return Box.from_points(moved)


def match(gt_boxes: List[Box], pred_boxes: List[Box], threshold: float = 0.5):
    """Greedy best-first matching on IoU."""
    pairs = []
    for i, gt in enumerate(gt_boxes):
        for j, pred in enumerate(pred_boxes):
            iou = gt.iou(pred)
            if iou > 0:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_gt, used_pred, matched = set(), set(), []
    for iou, i, j in pairs:
        if iou < threshold or i in used_gt or j in used_pred:
            continue
        used_gt.add(i)
        used_pred.add(j)
        matched.append((i, j, iou))
    return matched


def quad_iou(a: np.ndarray, b: np.ndarray, size=(600, 600)) -> float:
    def mask(quad):
        canvas = np.zeros((size[1], size[0]), np.uint8)
        pts = quad.astype(np.float32).copy()
        pts[:, 0] *= size[0] / 2400.0
        pts[:, 1] *= size[1] / 2400.0
        cv2.fillPoly(canvas, [pts.astype(np.int32)], 255)
        return canvas > 0

    ma, mb = mask(a), mask(b)
    union = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / union) if union else 0.0


def evaluate_sketch(json_path: Path, cfg: Config, examples: Path, write_images: bool = True) -> dict:
    gt = json.loads(json_path.read_text(encoding="utf-8"))
    image = cv2.imread(str(json_path.with_suffix(".png")))
    if image is None:
        raise FileNotFoundError(json_path.with_suffix(".png"))

    labels: Dict[int, str] = {}
    started = time.perf_counter()
    conversion = convert(image, cfg)
    elapsed = (time.perf_counter() - started) * 1000.0

    matrix = gt_to_page(gt, conversion, image.shape, cfg)
    gt_boxes = [transform_box(Box(*item["box"]), matrix) for item in gt["elements"]]
    gt_kinds = [item["kind"] for item in gt["elements"]]

    # A label pass the user could type in the app: the Arabic sketch gets one so
    # the generated page shows real Arabic words instead of placeholders.
    if gt.get("direction") == "rtl":
        used = set()
        for index, item in enumerate(gt["elements"]):
            if not item.get("label"):
                continue
            best, best_score = None, 0.35
            for element in conversion.elements:
                if element.absorbed or element.id in used:
                    continue
                iou = gt_boxes[index].iou(element.box)
                if iou < 0.25:
                    continue
                score = iou
                if FAMILY.get(element.kind) == FAMILY.get(item["kind"]):
                    score += 0.25
                if score > best_score:
                    best, best_score = element, score
            if best is not None:
                labels[best.id] = item["label"]
                used.add(best.id)
        if labels:
            from sketch2web.pipeline import rerender
            rerender(conversion, labels, cfg)

    pred = [e for e in conversion.elements if not e.absorbed]
    pred_boxes = [e.box for e in pred]

    matched = match(gt_boxes, pred_boxes, 0.5)
    tp = len(matched)
    precision = tp / max(1, len(pred_boxes))
    recall = tp / max(1, len(gt_boxes))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    mean_iou = float(np.mean([m[2] for m in matched])) if matched else 0.0

    exact, family = 0, 0
    per_kind: Dict[str, List[int]] = {}
    for i, j, _ in matched:
        want, got = gt_kinds[i], pred[j].kind
        per_kind.setdefault(want, [0, 0])
        per_kind[want][1] += 1
        if want == got:
            exact += 1
            family += 1
            per_kind[want][0] += 1
        elif FAMILY.get(want) == FAMILY.get(got):
            family += 1

    measured = measure_html(conversion.html)
    scale = cfg.render.design_width / conversion.page_w
    gt_design = [Box(b.x0 * scale, b.y0 * scale, b.x1 * scale, b.y1 * scale) for b in gt_boxes]
    rendered = [Box(b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])
                for b in measured["boxes"] if b.get("id") not in (None, "root")]
    best_per_gt: Dict[int, float] = {}
    for i, j, iou in match(gt_design, rendered, 0.0):
        best_per_gt.setdefault(i, iou)
    render_ious = list(best_per_gt.values())
    render_cov = sum(1 for v in render_ious if v >= 0.4) / max(1, len(gt_design))
    render_mean = float(np.mean([v for v in render_ious if v >= 0.4])) if render_cov else 0.0
    design_height = conversion.page_h * scale

    page_iou = 0.0
    if conversion.rectified.method == "sheet" and conversion.rectified.quad is not None:
        page_iou = quad_iou(np.float32(gt["paper_quad"]), conversion.rectified.quad.astype(np.float32))

    if write_images:
        examples.mkdir(parents=True, exist_ok=True)
        stem = gt["name"]
        height = int(max(900, min(2400, measured["page_height"] + 40)))
        shot = examples / f"{stem}_render.png"
        screenshot(conversion.html, shot, width=1280, height=height)
        if shot.exists():
            _to_jpg(shot, examples / f"{stem}_render.jpg")
            shot.unlink()
        _to_jpg(examples / f"{stem}_sketch.png", examples / f"{stem}_sketch.jpg",
                _shrink(image, 900))
        (examples / f"{stem}_sketch.png").unlink(missing_ok=True)
        overlay_img = cv2.imdecode(np.frombuffer(conversion.overlay_png, np.uint8), cv2.IMREAD_COLOR)
        _to_jpg(examples / f"{stem}_overlay.png", examples / f"{stem}_overlay.jpg",
                _shrink(overlay_img, 900))
        (examples / f"{stem}_overlay.png").unlink(missing_ok=True)
        (examples / f"{stem}.html").write_text(conversion.html, encoding="utf-8")

    return {
        "name": gt["name"],
        "page_detection": conversion.rectified.method,
        "page_iou": round(page_iou, 3),
        "gt_elements": len(gt_boxes),
        "predicted": len(pred_boxes),
        "matched": tp,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "mean_iou": round(mean_iou, 3),
        "class_exact": round(exact / max(1, tp), 3),
        "class_family": round(family / max(1, tp), 3),
        "render_coverage": round(render_cov, 3),
        "render_iou": round(render_mean, 3),
        "page_height": measured["page_height"],
        "design_height": round(design_height, 1),
        "labels": labels,
        "timings_ms": {k: round(v, 1) for k, v in conversion.timings.items()},
        "convert_ms": round(elapsed, 1),
        "per_kind": {k: {"hit": v[0], "total": v[1]} for k, v in sorted(per_kind.items())},
        "elements": [{"id": e.id, "kind": e.kind, "box": [round(v, 1) for v in e.box.to_list()]}
                     for e in pred],
    }


def _to_jpg(path: Path, target: Path, image: np.ndarray | None = None, quality: int = 86) -> None:
    data = image if image is not None else cv2.imread(str(path))
    if data is None:
        return
    cv2.imwrite(str(target), data, [int(cv2.IMWRITE_JPEG_QUALITY), quality])


def _shrink(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= width:
        return image
    scale = width / w
    return cv2.resize(image, (width, int(h * scale)), interpolation=cv2.INTER_AREA)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sketches", default="data/sketches")
    ap.add_argument("--out", default="examples")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    cfg = Config()
    sketch_dir, examples, reports = Path(args.sketches), Path(args.out), Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)

    files = sorted(sketch_dir.glob("*.json"))
    if args.only:
        wanted = {name.strip() for name in args.only.split(",")}
        files = [f for f in files if f.stem in wanted]

    results = []
    for path in files:
        result = evaluate_sketch(path, cfg, examples)
        results.append(result)
        print(f"{result['name']:14s} f1={result['f1']:.2f} cls={result['class_exact']:.2f} "
              f"render={result['render_iou']:.2f} (cov {result['render_coverage']:.2f}) "
              f"{result['convert_ms']:.0f}ms")

    summary = {
        "sketches": results,
        "mean": {
            key: round(float(np.mean([r[key] for r in results])), 3)
            for key in ("precision", "recall", "f1", "mean_iou", "class_exact",
                        "class_family", "render_coverage", "render_iou", "page_iou", "convert_ms")
        },
    }
    (reports / "evaluation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    (reports / "evaluation.md").write_text(_markdown(summary), encoding="utf-8")
    print(json.dumps(summary["mean"], indent=2))


def _markdown(summary: dict) -> str:
    rows = summary["sketches"]
    lines = ["# Evaluation", "",
             "Each sketch is synthesised (see `scripts/make_sketches.py`), run through the real",
             "pipeline, then the generated HTML is opened in headless Chrome and measured.", "",
             "| sketch | page | det. F1 | mean IoU | class (exact / family) | render IoU | coverage | ms |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['page_detection']} | {r['f1']:.2f} | {r['mean_iou']:.2f} | "
            f"{r['class_exact']:.2f} / {r['class_family']:.2f} | {r['render_iou']:.2f} | "
            f"{r['render_coverage']:.2f} | {r['convert_ms']:.0f} |")
    m = summary["mean"]
    lines += ["", "**Mean**", "",
              f"- detection precision {m['precision']:.2f}, recall {m['recall']:.2f}, F1 {m['f1']:.2f}",
              f"- matched-region IoU {m['mean_iou']:.2f}",
              f"- element class accuracy {m['class_exact']:.2f} exact, {m['class_family']:.2f} within family",
              f"- rendered layout IoU {m['render_iou']:.2f} on {m['render_coverage']*100:.0f}% of ground-truth boxes",
              f"- page (sheet) IoU {m['page_iou']:.2f}",
              f"- conversion time {m['convert_ms']:.0f} ms per sketch (one CPU core)", "",
              "Per-sketch detail is in `reports/evaluation.json`."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
