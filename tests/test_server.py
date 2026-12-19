import io
import json

import cv2
import pytest
from fastapi.testclient import TestClient

from sketch2web.server import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app(data_dir=str(tmp_path))
    return TestClient(app)


@pytest.fixture()
def png(sketch):
    ok, buffer = cv2.imencode(".png", sketch)
    assert ok
    return buffer.tobytes()


def test_health(client):
    assert client.get("/api/health").json()["ok"] is True


def test_index_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "من الورقة إلى صفحة" in response.text


def test_convert_and_fetch(client, png):
    response = client.post("/api/convert", files={"file": ("s.png", png, "image/png")})
    assert response.status_code == 200
    data = response.json()
    assert data["summary"]["counts"]["elements"] >= 5
    assert client.get(data["page_url"]).status_code == 200
    assert client.get(data["overlay_url"]).status_code == 200
    assert client.get(data["sketch_url"]).status_code == 200
    download = client.get(data["download_url"])
    assert download.status_code == 200
    assert "attachment" in download.headers["content-disposition"]


def test_relabel_updates_the_page(client, png):
    data = client.post("/api/convert", files={"file": ("s.png", png, "image/png")}).json()
    target = next(el for el in data["summary"]["elements"]
                  if el["kind"] in ("title", "heading", "text", "subtitle"))
    response = client.post(f"/api/relabel/{data['id']}", json={str(target["id"]): "كلام جديد"})
    assert response.status_code == 200
    assert "كلام جديد" in client.get(data["page_url"]).text


def test_unknown_result_is_404(client):
    assert client.get("/api/result/nope/index.html").status_code == 404
    assert client.post("/api/relabel/nope", json={"0": "x"}).status_code == 404


def test_empty_upload_is_rejected(client):
    response = client.post("/api/convert", files={"file": ("s.png", b"", "image/png")})
    assert response.status_code == 400


def test_bad_image_is_rejected(client):
    response = client.post("/api/convert", files={"file": ("s.png", b"hello", "image/png")})
    assert response.status_code == 422
