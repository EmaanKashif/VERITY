"""VERITY API. Run from backend/:  uvicorn app.main:app --port 8000"""
import io
import json
import os
import threading
import time
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import canon, metadata
from .probability import Calibrator, analyze_logit, sigmoid

Image.MAX_IMAGE_PIXELS = 50_000_000
warnings.simplefilter("error", Image.DecompressionBombWarning)

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 15 * 1024 * 1024
DEV_STUB = os.environ.get("VERITY_DEV_STUB") == "1"


def artifacts_dir() -> Path:
    return Path(os.environ.get("VERITY_ARTIFACTS", ROOT / "artifacts"))


class State:
    detector = None
    error = None
    lock = threading.Lock()
    cal_cache = (None, None)  # (mtime, (Calibrator, tau))


S = State()


def _load_detector():
    try:
        if DEV_STUB:
            from .stub import StubDetector
            S.detector = StubDetector()
        else:
            from .detector import Detector
            S.detector = Detector()
    except Exception as e:  # keep the API up so /api/health can explain the problem
        S.error = f"{type(e).__name__}: {e}"


@asynccontextmanager
async def lifespan(_):
    await run_in_threadpool(_load_detector)
    yield


app = FastAPI(title="VERITY API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


def load_calibrator():
    path = artifacts_dir() / "calibrator.json"
    if not path.exists():
        return None, None
    mtime = path.stat().st_mtime
    if S.cal_cache[0] != mtime:
        d = json.loads(path.read_text())
        S.cal_cache = (mtime, (Calibrator.from_dict(d), d.get("stability_tau")))
    return S.cal_cache[1]


@app.get("/api/health")
def health():
    cal, _ = load_calibrator()
    return {"status": "ok", "model_ready": S.detector is not None, "model_error": S.error,
            "model": getattr(S.detector, "name", None), "device": getattr(S.detector, "device", None),
            "calibrated": cal is not None, "calibration_method": cal.method if cal else None,
            "metrics_available": (artifacts_dir() / "metrics.json").exists(), "dev_stub": DEV_STUB}


@app.get("/api/metrics")
def metrics():
    path = artifacts_dir() / "metrics.json"
    if not path.exists():
        raise HTTPException(404, "metrics.json not found. Run the evaluation pipeline (python -m ml.calibrate).")
    return JSONResponse(json.loads(path.read_text()))


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), prior: float = Form(0.5), stability: bool = Form(True)):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 15 MB.")
    if not 0.001 <= prior <= 0.999:
        raise HTTPException(422, "prior must be between 0.001 and 0.999.")
    return await run_in_threadpool(_analyze, data, prior, stability)


def _analyze(data: bytes, prior: float, stability: bool):
    if S.detector is None:
        raise HTTPException(503, f"Model not ready. {S.error or 'Still loading.'}")
    t0 = time.time()
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise HTTPException(400, "Could not read this file as an image (or it is too large).")
    facts = metadata.facts(img, data)
    meta = metadata.extract(img, data)
    c = canon.canonicalize(img)
    perts = canon.perturbations(c) if stability else {}
    with S.lock:
        zs = S.detector.logits([c] + list(perts.values()))
    z = float(zs[0])
    zp = {k: float(v) for k, v in zip(perts, zs[1:])}

    out = {"calibrated": False, "logit": z, "p_raw_sigmoid": float(sigmoid(z)),
           "verdict": "uncalibrated", "reasons": [], "dev_stub": DEV_STUB,
           "image": facts, "metadata": meta, "stability": None}
    cal, tau = load_calibrator()
    if cal is not None:
        res = analyze_logit(cal, z, prior=prior, z_perturbed=zp or None, tau=tau,
                            too_small=min(img.size) < canon.MIN_SIDE_OK)
        out.update(res)
        out["calibrated"] = True
    elif zp:
        out["stability"] = {"ran": True, "deltas": {}, "max_abs_delta": 0, "tau": None, "unstable": False,
                            "raw_logits": zp}
    out["timing_ms"] = int((time.time() - t0) * 1000)
    out["detector"] = {"name": S.detector.name, "device": S.detector.device}
    return out


_dist = ROOT.parent / "frontend" / "dist"
if _dist.exists():  # single-process demo: `npm run build` then uvicorn serves the UI too
    app.mount("/", StaticFiles(directory=_dist, html=True), name="ui")
