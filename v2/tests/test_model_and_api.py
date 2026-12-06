"""Grad-CAM, the input check and the API, using the promoted model in artifacts/."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from brainmri.config import MODEL_PATH
from brainmri.input_check import INPUT_CHECK_PATH, colour_fraction, synthetic_non_mri
from conftest import ROOT

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(),
                                reason="train a model first: python scripts/train.py --promote")
needs_input_check = pytest.mark.skipif(not INPUT_CHECK_PATH.exists(),
                                       reason="run python scripts/calibrate_input_check.py first")
SAMPLES = ROOT / "api" / "static" / "samples"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    os.environ["PREDICTION_LOG"] = str(tmp_path_factory.mktemp("logs") / "p.jsonl")
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_gradcam_heatmap_range():
    from tensorflow import keras

    from brainmri.gradcam import gradcam_heatmap, overlay
    model = keras.models.load_model(MODEL_PATH, compile=False)
    x = np.random.default_rng(0).random((1, 50, 50, 3), dtype=np.float32)
    heat = gradcam_heatmap(model, x)
    assert heat.ndim == 2 and 0 <= heat.min() and heat.max() <= 1
    assert overlay((x[0] * 255).astype("uint8"), heat).shape == (256, 256, 3)


def test_gradcam_logit_matches_model_output():
    """Grad-CAM differentiates the logit; it must be the same model as the one served."""
    from tensorflow import keras

    from brainmri.gradcam import logit
    model = keras.models.load_model(MODEL_PATH, compile=False)
    x = np.random.default_rng(1).random((4, 50, 50, 3), dtype=np.float32)
    expected = model.predict(x, verbose=0).ravel()
    assert np.allclose(1 / (1 + np.exp(-logit(model, x))), expected, atol=1e-5)


def test_colour_fraction_is_zero_for_greyscale():
    grey = np.repeat(np.random.default_rng(2).random((1, 50, 50, 1), dtype=np.float32), 3, axis=-1)
    assert colour_fraction(grey)[0] == 0


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"]


def test_model_info_has_metrics(client):
    card = client.get("/model-info").json()
    assert "test_metrics" in card and 0 < card["threshold"] < 1


@pytest.mark.parametrize("name,expected", [("tumor_1.jpg", "tumor"), ("no_tumor_1.jpg", "no_tumor")])
def test_predict_samples(client, name, expected):
    r = client.post("/predict", files={"file": (name, (SAMPLES / name).read_bytes(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == expected
    assert 0 <= body["tumor_probability"] <= 1 and body["gradcam_image"]


@needs_input_check
@pytest.mark.parametrize("name", sorted(p.name for p in SAMPLES.glob("*.jpg")))
def test_input_check_accepts_all_demo_samples(client, name):
    r = client.post("/predict", files={"file": (name, (SAMPLES / name).read_bytes(), "image/jpeg")})
    assert r.status_code == 200, r.json()


@needs_input_check
@pytest.mark.parametrize("name", ["timetable", "colourful shapes", "plain white"])
def test_predict_rejects_non_mri(client, name):
    r = client.post("/predict", files={"file": ("x.png", synthetic_non_mri()[name], "image/png")})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["code"] == "not_mri" and detail["reasons"]


def test_predict_rejects_non_image(client):
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_metrics_endpoint(client):
    assert "predictions_total" in client.get("/metrics").text
