"""
"Is this upload actually a brain MRI slice?"

The classifier only knows two answers (tumor / no tumor), so it will confidently
label ANY picture, even a timetable. This module rejects inputs that don't look
like the training data BEFORE a prediction is made. Three checks, all calibrated
on real MRIs by scripts/calibrate_input_check.py (saved in artifacts/input_check.json):

  1. colour     - MRI slices are greyscale; too many coloured pixels -> reject
  2. brightness - average brightness must be in the range seen in training
  3. features   - the model's own internal features (the 128-unit layer before the
                  output) must be close to those of training MRIs. Distance is the
                  Mahalanobis distance to the nearest class mean (Lee et al., 2018),
                  with the cutoff set so ~99.5% of held-out real MRIs pass.

If artifacts/input_check.json is missing, the API skips the check (and says so in /health).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import ARTIFACTS

INPUT_CHECK_PATH = ARTIFACTS / "input_check.json"
COLOUR_PIXEL = 0.15   # a pixel counts as "coloured" if max(R,G,B) - min(R,G,B) > 0.15


# ---- simple image statistics (x: model input, shape (N, 50, 50, 3), values in [0, 1]) ----
def colour_fraction(x: np.ndarray) -> np.ndarray:
    """Share of pixels that are clearly coloured (0 for a greyscale image)."""
    chroma = x.max(axis=-1) - x.min(axis=-1)
    return (chroma > COLOUR_PIXEL).mean(axis=(1, 2))


def brightness(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=(1, 2, 3))


# ---- feature-distance check ---------------------------------------------------------
def feature_model(model):
    """Same network, but returns the 128 features that feed the final output layer."""
    from tensorflow import keras
    return keras.Model(model.inputs, model.get_layer("tumor_probability").input)


def fit_gaussian(features: np.ndarray, labels: np.ndarray, shrinkage: float = 0.1):
    """Per-class means + one shared (shrunk) covariance. Returns (means, precision matrix)."""
    features = features.astype("float64")
    means = np.stack([features[labels == c].mean(axis=0) for c in (0, 1)])
    centred = features - means[labels]
    cov = centred.T @ centred / len(features)
    dim = cov.shape[0]
    cov = (1 - shrinkage) * cov + shrinkage * (np.trace(cov) / dim) * np.eye(dim)
    return means, np.linalg.inv(cov)


def mahalanobis(features: np.ndarray, means: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Distance from each feature vector to the NEAREST class mean."""
    features = features.astype("float64")
    dists = []
    for m in means:
        diff = features - m
        dists.append(np.einsum("ij,jk,ik->i", diff, precision, diff))
    return np.sqrt(np.maximum(np.min(dists, axis=0), 0))


# ---- the checker used by the API ----------------------------------------------------
@dataclass
class CheckResult:
    ok: bool
    reasons: list[str]
    scores: dict


class InputChecker:
    def __init__(self, model, reference: dict):
        self.ref = reference
        self.thresholds = reference["thresholds"]
        self.features = feature_model(model)
        self.means = np.array(reference["feature_means"], dtype="float64")
        self.precision = np.array(reference["feature_precision"], dtype="float64")

    @classmethod
    def load(cls, model, path: Path = INPUT_CHECK_PATH) -> "InputChecker | None":
        if not Path(path).exists():
            return None
        return cls(model, json.loads(Path(path).read_text()))

    def scores(self, x: np.ndarray) -> dict:
        feats = self.features.predict(x, batch_size=256, verbose=0)
        return {
            "colour_fraction": colour_fraction(x),
            "brightness": brightness(x),
            "feature_distance": mahalanobis(feats, self.means, self.precision),
        }

    def passes(self, s: dict) -> np.ndarray:
        t = self.thresholds
        return ((s["colour_fraction"] <= t["max_colour_fraction"])
                & (s["brightness"] >= t["min_brightness"])
                & (s["brightness"] <= t["max_brightness"])
                & (s["feature_distance"] <= t["max_feature_distance"]))

    def check(self, x: np.ndarray) -> CheckResult:
        """Check ONE image (x shape (1, 50, 50, 3))."""
        s = {k: float(v[0]) for k, v in self.scores(x).items()}
        t = self.thresholds
        reasons = []
        if s["colour_fraction"] > t["max_colour_fraction"]:
            reasons.append("It contains colour, but MRI slices are greyscale.")
        if not t["min_brightness"] <= s["brightness"] <= t["max_brightness"]:
            reasons.append("Its brightness is outside the range of the MRI scans the model learned from.")
        if s["feature_distance"] > t["max_feature_distance"]:
            reasons.append("It doesn't resemble the brain MRI slices the model was trained on.")
        return CheckResult(ok=not reasons, reasons=reasons,
                           scores={k: round(v, 4) for k, v in s.items()})

    def summary(self) -> dict:
        return self.ref.get("summary", {})


# ---- synthetic non-MRI images (used by the calibration script and the tests) ------------
def _png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def synthetic_non_mri() -> dict[str, bytes]:
    rng = np.random.default_rng(0)
    h, w = 600, 800

    timetable = np.full((h, w, 3), 255, np.uint8)            # like a uni timetable screenshot
    for x in range(80, w, 100):
        cv2.line(timetable, (x, 0), (x, h), (225, 225, 225), 1)
    for y in range(40, h, 40):
        cv2.line(timetable, (0, y), (w, y), (230, 230, 230), 1)
    for (x, y, bw, bh, colour) in [(100, 60, 160, 130, (150, 210, 150)), (560, 60, 80, 170, (120, 170, 240)),
                                   (380, 330, 90, 120, (240, 210, 170)), (100, 480, 80, 110, (170, 190, 215))]:
        cv2.rectangle(timetable, (x, y), (x + bw, y + bh), colour, -1)
        cv2.putText(timetable, "COMP 5001", (x + 5, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1)

    document = np.full((h, w, 3), 250, np.uint8)               # greyscale text page
    for y in range(60, h - 40, 32):
        cv2.putText(document, "Lorem ipsum dolor sit amet consectetur", (40, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)

    blobs = np.zeros((h, w, 3), np.uint8)                       # colourful "photo"
    for _ in range(40):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.circle(blobs, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(20, 120)), c, -1)

    gradient = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
    return {
        "timetable": _png(timetable),
        "text document (greyscale)": _png(document),
        "colourful shapes": _png(blobs),
        "colour noise": _png(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)),
        "plain white": _png(np.full((h, w, 3), 255, np.uint8)),
        "grey gradient": _png(cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)),
    }
