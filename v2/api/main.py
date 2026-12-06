"""
Brain Tumor Detector v2: model API.

Run locally:   uvicorn api.main:app --reload --port 8000
Docs:          http://localhost:8000/docs      Demo page:  http://localhost:8000/

Endpoints
  GET  /            demo web page (upload a scan, see the prediction + Grad-CAM)
  GET  /health      liveness check used by Docker / Cloud Run
  GET  /model-info  the model card: version, threshold, honest test metrics, input check
  POST /predict     upload an MRI image -> tumor probability, label, Grad-CAM heatmap
                    (non-MRI images are rejected with HTTP 422, code "not_mri")
  GET  /metrics     Prometheus metrics (request counts, latency, prediction mix)

Monitoring: every prediction writes one JSON line (no image data, for privacy) to
stdout (picked up by Cloud Logging on Cloud Run) and to PREDICTION_LOG, which
monitoring/drift_report.py compares against the training data.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fastapi import FastAPI, File, HTTPException, Query, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, PlainTextResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from brainmri.config import MODEL_CARD, MODEL_PATH  # noqa: E402
from brainmri.gradcam import gradcam_heatmap, overlay  # noqa: E402
from brainmri.input_check import InputChecker  # noqa: E402
from brainmri.preprocess import InvalidImageError, image_stats, prepare_upload  # noqa: E402

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
DEFAULT_LOG = Path(__file__).resolve().parents[1] / "logs" / "predictions.jsonl"
DISCLAIMER = "Research/education demo only. Not a medical device. Do not use for diagnosis."
NOT_MRI_MESSAGE = "This doesn't look like a brain MRI slice, so no prediction was made."

log = logging.getLogger("brain-api")
logging.basicConfig(level=logging.INFO, format="%(message)s")

# ---- Prometheus metrics ---------------------------------------------------------
PREDICTIONS = Counter("predictions_total", "Predictions served", ["label"])
ERRORS = Counter("prediction_errors_total", "Rejected or failed requests", ["reason"])
LATENCY = Histogram("prediction_latency_seconds", "End-to-end /predict latency",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5))
PROBABILITY = Histogram("tumor_probability", "Distribution of predicted probabilities",
                        buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))

STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the model once at startup (not on every request)."""
    from tensorflow import keras

    model_path = Path(os.getenv("MODEL_PATH", MODEL_PATH))
    if not model_path.exists():
        raise RuntimeError(f"Model not found at {model_path}. Train one with scripts/train.py --promote")
    STATE["model"] = keras.models.load_model(model_path, compile=False)
    STATE["card"] = json.loads(MODEL_CARD.read_text()) if MODEL_CARD.exists() else {}
    STATE["threshold"] = float(STATE["card"].get("threshold", 0.5))
    STATE["version"] = STATE["card"].get("model_version", "unknown")
    STATE["checker"] = InputChecker.load(STATE["model"])
    STATE["model"].predict(np.zeros((1, 50, 50, 3), dtype="float32"), verbose=0)  # warm-up
    if STATE["checker"]:
        STATE["checker"].check(np.zeros((1, 50, 50, 3), dtype="float32"))          # warm-up
    log.info(json.dumps({"event": "model_loaded", "model_version": STATE["version"],
                         "threshold": STATE["threshold"],
                         "input_check": STATE["checker"] is not None}))
    if STATE["checker"] is None:
        log.warning("artifacts/input_check.json not found: non-MRI images will NOT be rejected. "
                    "Run scripts/calibrate_input_check.py")
    yield
    STATE.clear()


app = FastAPI(
    title="Brain Tumor Detector v2",
    version="2.1.0",
    description="CNN classifier for 2D brain MRI slices with Grad-CAM explanations. "
                "Images that don't look like brain MRIs are rejected before prediction. " + DISCLAIMER,
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Prediction(BaseModel):
    request_id: str
    label: str
    tumor_probability: float
    threshold: float
    model_version: str
    latency_ms: float
    cropped_image: str           # base64 PNG of the brain crop the model saw
    gradcam_image: str | None    # base64 PNG heatmap overlay (if explain=true)
    disclaimer: str = DISCLAIMER


def _png_b64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def _log_prediction(record: dict) -> None:
    line = json.dumps(record)
    log.info(line)                                   # stdout -> Cloud Logging
    log_file = Path(os.getenv("PREDICTION_LOG", DEFAULT_LOG))
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a") as f:
            f.write(line + "\n")
    except OSError:
        pass                                         # read-only disk: stdout still has it


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in STATE, "model_version": STATE.get("version"),
            "input_check": STATE.get("checker") is not None}


@app.get("/model-info")
def model_info():
    card = dict(STATE.get("card", {}))
    if STATE.get("checker"):
        card["input_check"] = STATE["checker"].summary()
    return card


@app.get("/metrics", include_in_schema=False)
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=Prediction,
          responses={422: {"description": "Not recognised as a brain MRI (detail.code = 'not_mri')"}})
async def predict(file: UploadFile = File(..., description="Brain MRI slice (JPG or PNG)"),
                  explain: bool = Query(True, description="Include a Grad-CAM heatmap")):
    start = time.perf_counter()
    data = await file.read()
    if not data:
        ERRORS.labels("empty").inc()
        raise HTTPException(400, "Empty file.")
    if len(data) > MAX_UPLOAD_BYTES:
        ERRORS.labels("too_large").inc()
        raise HTTPException(413, "File too large (max 5 MB).")
    try:
        x, cropped = prepare_upload(data)
    except InvalidImageError as exc:
        ERRORS.labels("invalid_image").inc()
        raise HTTPException(400, str(exc)) from exc

    # Is it an MRI at all? The classifier can only say tumor / no tumor, so check first.
    checker = STATE.get("checker")
    if checker:
        result = checker.check(x)
        if not result.ok:
            ERRORS.labels("not_mri").inc()
            _log_prediction({
                "event": "rejected_not_mri", "request_id": uuid.uuid4().hex[:12],
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "model_version": STATE["version"], **result.scores,
            })
            raise HTTPException(422, detail={"code": "not_mri", "message": NOT_MRI_MESSAGE,
                                             "reasons": result.reasons})

    model = STATE["model"]
    prob = float(model.predict(x, verbose=0)[0, 0])
    label = "tumor" if prob >= STATE["threshold"] else "no_tumor"
    heat_b64 = _png_b64(overlay(cropped, gradcam_heatmap(model, x))) if explain else None
    latency = time.perf_counter() - start

    PREDICTIONS.labels(label).inc()
    LATENCY.observe(latency)
    PROBABILITY.observe(prob)
    request_id = uuid.uuid4().hex[:12]
    _log_prediction({
        "event": "prediction", "request_id": request_id,
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": STATE["version"], "label": label,
        "tumor_probability": round(prob, 5), "latency_ms": round(latency * 1000, 1),
        **{k: round(v, 5) for k, v in image_stats(x).items()},
    })
    return Prediction(
        request_id=request_id, label=label, tumor_probability=round(prob, 4),
        threshold=STATE["threshold"], model_version=STATE["version"],
        latency_ms=round(latency * 1000, 1),
        cropped_image=_png_b64(cv2.resize(cropped, (256, 256), interpolation=cv2.INTER_AREA)),
        gradcam_image=heat_b64,
    )
