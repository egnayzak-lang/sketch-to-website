# Model card: sketch to website

## What this is

A classical computer-vision pipeline that turns a photographed page sketch into
an HTML page. There is no trained model in it: every stage is deterministic
image processing plus explicit rules, which is why it runs on a CPU in about
half a second, needs no API key, and can explain any decision it makes.

## Method, stage by stage

| stage | method | why this one |
|---|---|---|
| page detection | Canny edges, contour approximation to four corners, validation by area, aspect and paper-vs-desk contrast | works on a desk photo and degrades to "use the whole frame" on a scan |
| rectification | perspective transform to a fixed 1600 px-wide page | makes every later threshold a page-relative number |
| illumination | divide by a large morphological closing, then Sauvola binarisation | a single global threshold loses either the shadow or the faint strokes |
| structure | morphological opening with long thin kernels (one pixel wide, so a two-pixel pen stroke survives) | text cannot survive an opening that long; box sides can |
| boxes | closed contours in the structure mask, approximated to quadrilaterals, validated by border ink coverage | a box drawn with gaps at the corners still counts if most of its outline is there |
| pictures | long diagonal strokes inside a box, or ink density with no text lines | the two usual ways people mark "image goes here" |
| text lines | connected components grouped by horizontal gap and vertical overlap | no font, no OCR, no language assumption |
| paragraphs | stacked lines with overlapping extents and a shared edge (left or right, so RTL works) | a block of prose reads as one element |
| naming | ordered rules on size, position, aspect and contents | a rule you can read is a rule you can argue with |
| layout | per-container CSS grid whose tracks are the drawn edges | keeps the sketch's proportions without absolute positioning |
| text | placeholder phrases sized to the block; optional tesseract | the honest boundary: layout yes, words no |

## Data

No training data. The evaluation uses six sketches drawn by
`scripts/make_sketches.py` from layout specifications, then "photographed" by
the same script (perspective, shadow band, blur, noise, JPEG). They are
synthetic; a photo of a real sketch on real paper is the untested case.

## Evaluation

See `reports/evaluation.md`. Headline numbers on those six sketches:

- sheet found: IoU 0.83 against the true paper corners;
- regions: precision 0.58, recall 0.61, F1 0.60 at IoU ≥ 0.5;
- matched regions fit their ground truth at IoU 0.88;
- naming: 0.84 exact, 0.86 within the same family;
- the rendered page keeps the drawn layout at IoU 0.84 on 58% of boxes;
- ~470 ms per sketch on one CPU core.

Precision and recall are measured against my own ground-truth granularity, so
they punish disagreements about *where an element ends* as much as real
mistakes.

## What it is good at

- Single-page layouts with clear blocks: headers, heroes, cards, forms, footers.
- Photos with perspective, shadow, and uneven light.
- Arabic pages: right-aligned text is read the same way as left-aligned, and the
  generated page is RTL with correct shaping.

## What it is not good at

- Reading handwriting. It never tries. Text is placeholder unless you type
  labels or enable the optional OCR pass.
- Dense screens with many small blocks and tight gutters (the dashboard sketch
  scores 0.48 F1).
- Sketches where regions touch or overlap heavily.
- Multi-page, whiteboards at extreme angles, and photos where the paper is not
  the brightest thing in the frame.

## Ethical notes

The tool runs locally on the user's machine, uploads nothing, and stores
converted pages in a temporary folder. The only optional network step in the
whole project is nothing at all: tesseract runs locally too. Generated pages
contain no external assets, no trackers and no scripts.

## When to use it

Use it to get from a paper idea to a page skeleton in one step, and to show
someone what you mean without describing it. Do not use it as a design tool: the
output is a starting point with placeholder text, not a finished page.
