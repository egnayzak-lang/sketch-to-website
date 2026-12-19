"""The app: upload or photograph a sketch, get a page back.

The conversion is stateless; each result is written to a small folder under the
data directory so the browser can open the page, download it, and ask for a
re-render with different labels without redoing the vision work.
"""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Config
from .pipeline import Conversion, convert, rerender

STATIC = Path(__file__).resolve().parent / "static"
MAX_BYTES = 12 * 1024 * 1024


def create_app(config_path: Optional[str] = None, data_dir: Optional[str] = None) -> FastAPI:
    cfg = Config.load(config_path)
    root = Path(data_dir or Path(tempfile.gettempdir()) / "sketch2web")
    root.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="Sketch to website", version="1.0")
    app.state.cfg = cfg
    app.state.root = root
    results: Dict[str, Conversion] = {}
    app.state.results = results

    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "design_width": cfg.render.design_width}

    @app.post("/api/convert")
    async def convert_endpoint(file: UploadFile = File(...),
                               labels: str = Form(default="")) -> JSONResponse:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="empty upload")
        if len(raw) > MAX_BYTES:
            raise HTTPException(status_code=413, detail="image larger than 12 MB")
        label_map: Dict[int, str] = {}
        if labels.strip():
            try:
                label_map = {int(k): str(v) for k, v in json.loads(labels).items()}
            except Exception:
                raise HTTPException(status_code=400, detail="labels must be a JSON object")
        try:
            result = convert(raw, cfg, label_map)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        return JSONResponse(_payload(result, root, results))

    @app.post("/api/relabel/{result_id}")
    async def relabel_endpoint(result_id: str, labels: Dict[str, str]) -> JSONResponse:
        result = results.get(result_id)
        if result is None:
            raise HTTPException(status_code=404, detail="unknown result")
        mapping = {int(k): v for k, v in labels.items()}
        rerender(result, mapping, cfg)
        folder = root / result_id
        (folder / "index.html").write_text(result.html, encoding="utf-8")
        return JSONResponse(_payload(result, root, results))

    @app.get("/api/result/{result_id}/index.html", response_class=HTMLResponse)
    def result_page(result_id: str) -> str:
        path = root / result_id / "index.html"
        if not path.exists():
            raise HTTPException(status_code=404, detail="unknown result")
        return path.read_text(encoding="utf-8")

    @app.get("/api/result/{result_id}/overlay.png")
    def result_overlay(result_id: str) -> FileResponse:
        path = root / result_id / "overlay.png"
        if not path.exists():
            raise HTTPException(status_code=404, detail="unknown result")
        return FileResponse(str(path), media_type="image/png")

    @app.get("/api/result/{result_id}/sketch.png")
    def result_sketch(result_id: str) -> FileResponse:
        path = root / result_id / "sketch.png"
        if not path.exists():
            raise HTTPException(status_code=404, detail="unknown result")
        return FileResponse(str(path), media_type="image/png")

    @app.get("/api/result/{result_id}/download")
    def result_download(result_id: str) -> FileResponse:
        path = root / result_id / "index.html"
        if not path.exists():
            raise HTTPException(status_code=404, detail="unknown result")
        return FileResponse(str(path), media_type="text/html",
                            filename=f"sketch-page-{result_id[:6]}.html")

    return app


def _payload(result: Conversion, root: Path, results: Dict[str, Conversion]) -> dict:
    result_id = uuid.uuid4().hex[:12]
    folder = root / result_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.html").write_text(result.html, encoding="utf-8")
    (folder / "overlay.png").write_bytes(result.overlay_png)
    (folder / "sketch.png").write_bytes(result.page_png)
    (folder / "layout.json").write_text(json.dumps(result.summary(), indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    results[result_id] = result
    return {
        "id": result_id,
        "page_url": f"/api/result/{result_id}/index.html",
        "overlay_url": f"/api/result/{result_id}/overlay.png",
        "sketch_url": f"/api/result/{result_id}/sketch.png",
        "download_url": f"/api/result/{result_id}/download",
        "summary": result.summary(),
        "texts": {str(k): v for k, v in result.texts.items()},
    }


