import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import probability as P


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("VERITY_DEV_STUB", "1")
    monkeypatch.setenv("VERITY_ARTIFACTS", str(tmp_path))
    import importlib

    from app import main
    importlib.reload(main)
    with TestClient(main.app) as c:
        c.tmp, c.main = tmp_path, main
        yield c


def png(w=400, h=300, color=(120, 90, 200)):
    b = io.BytesIO()
    Image.new("RGB", (w, h), color).save(b, "PNG")
    return b.getvalue()


def write_calibrator(tmp):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1500)
    z = rng.normal(0, 1, 1500) + 2 * (y - 0.5)
    cal = P.fit_calibrator("platt", z, y, n_boot=30)
    (tmp / "calibrator.json").write_text(json.dumps({**cal.to_dict(), "stability_tau": 0.3}))


def test_health_and_uncalibrated_analyze(client):
    h = client.get("/api/health").json()
    assert h["model_ready"] and not h["calibrated"] and h["dev_stub"]
    r = client.post("/api/analyze", files={"file": ("a.png", png(), "image/png")})
    assert r.status_code == 200
    j = r.json()
    assert j["verdict"] == "uncalibrated" and j["calibrated"] is False and "logit" in j
    assert j["image"]["width"] == 400 and len(j["image"]["sha256"]) == 64


def test_calibrated_analyze_and_prior(client):
    write_calibrator(client.tmp)
    a = client.post("/api/analyze", files={"file": ("a.png", png(), "image/png")}, data={"prior": "0.5"}).json()
    b = client.post("/api/analyze", files={"file": ("a.png", png(), "image/png")}, data={"prior": "0.05"}).json()
    assert a["calibrated"] and a["method"] == "platt"
    assert 0 <= a["posterior_ci"][0] <= a["posterior"] <= a["posterior_ci"][1] <= 1
    assert a["stability"]["ran"] and set(a["stability"]["deltas"]) == {"jpeg75", "resize075"}
    assert b["posterior"] < a["posterior"]
    assert a["p_cal"] == pytest.approx(b["p_cal"])  # prior must not change the calibrated score


def test_small_image_abstains(client):
    write_calibrator(client.tmp)
    j = client.post("/api/analyze", files={"file": ("s.png", png(100, 100, (250, 250, 250)), "image/png")}).json()
    assert j["verdict"] == "inconclusive" and "image_too_small" in j["reasons"]


def test_rejects_bad_input(client):
    assert client.post("/api/analyze", files={"file": ("x.png", b"not an image", "image/png")}).status_code == 400
    assert client.post("/api/analyze", files={"file": ("a.png", png(), "image/png")}, data={"prior": "2"}).status_code == 422


def test_metrics_404_until_pipeline_runs(client):
    assert client.get("/api/metrics").status_code == 404
