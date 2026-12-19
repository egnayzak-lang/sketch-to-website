"""Convert one sketch from the command line.

    python -m sketch2web.cli sketch.png --out out/
    python -m sketch2web.cli sketch.png --out out/ --labels labels.json
    python -m sketch2web.cli sketch.png --set classify.title_ratio=1.5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Config
from .pipeline import convert


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn a photographed sketch into a web page.")
    parser.add_argument("image", help="photo or scan of the sketch")
    parser.add_argument("--out", default="out", help="folder for index.html and the overlay")
    parser.add_argument("--config", default=None, help="path to a config.yaml")
    parser.add_argument("--labels", default=None, help="JSON file of {element id: text}")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override one config value (repeatable)")
    args = parser.parse_args()

    cfg = Config.load(args.config).with_overrides(args.set)
    labels = {}
    if args.labels:
        labels = {int(k): str(v) for k, v in json.loads(Path(args.labels).read_text("utf-8")).items()}

    result = convert(args.image, cfg, labels)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(result.html, encoding="utf-8")
    (out / "overlay.png").write_bytes(result.overlay_png)
    (out / "layout.json").write_text(json.dumps(result.summary(), indent=2, ensure_ascii=False),
                                     encoding="utf-8")
    counts = result.summary()["counts"]
    print(f"{args.image}: {counts['elements']} elements, {counts['boxes']} boxes, "
          f"{result.timings['total']:.0f} ms -> {out / 'index.html'}")


if __name__ == "__main__":
    main()
