# Evaluation

Each sketch is synthesised (see `scripts/make_sketches.py`), run through the real
pipeline, then the generated HTML is opened in headless Chrome and measured.

| sketch | page | det. F1 | mean IoU | class (exact / family) | render IoU | coverage | ms |
|---|---|---|---|---|---|---|---|
| arabic_rtl | sheet | 0.65 | 0.87 | 0.82 / 0.82 | 0.86 | 0.65 | 506 |
| dashboard | sheet | 0.48 | 0.84 | 0.80 / 0.93 | 0.84 | 0.43 | 485 |
| landing | sheet | 0.58 | 0.90 | 0.92 / 0.92 | 0.82 | 0.68 | 533 |
| landing_scan | frame | 0.60 | 0.91 | 0.92 / 0.92 | 0.83 | 0.68 | 462 |
| product | sheet | 0.61 | 0.89 | 0.82 / 0.82 | 0.86 | 0.56 | 502 |
| sparse | sheet | 0.67 | 0.85 | 0.75 / 0.75 | 0.85 | 0.50 | 349 |

**Mean**

- detection precision 0.58, recall 0.61, F1 0.60
- matched-region IoU 0.88
- element class accuracy 0.84 exact, 0.86 within family
- rendered layout IoU 0.84 on 58% of ground-truth boxes
- page (sheet) IoU 0.83
- conversion time 473 ms per sketch (one CPU core)

Per-sketch detail is in `reports/evaluation.json`.
