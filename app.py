"""Run the sketch-to-website app.

    python app.py                     # http://127.0.0.1:8000
    python app.py --open              # ...and open the browser
    python app.py --port 9000 --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from src.sketch2web.server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn a photographed sketch into a web page.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", default=None, help="path to a config.yaml")
    parser.add_argument("--data", default=None, help="where converted pages are stored")
    parser.add_argument("--open", action="store_true", help="open the browser when ready")
    args = parser.parse_args()

    app = create_app(args.config, args.data)
    url = f"http://{args.host}:{args.port}/"
    if args.open:
        threading.Thread(target=_open_later, args=(url,), daemon=True).start()
    print(f"sketch-to-website on {url}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def _open_later(url: str, delay: float = 1.2) -> None:
    time.sleep(delay)
    webbrowser.open(url)


if __name__ == "__main__":
    main()
