"""
ONE preprocessing pipeline, used by training, evaluation AND the API.

v1 had a training/serving skew bug: training divided pixels by 255, but the app and
the evaluation code fed raw 0-255 pixels to the model. Keeping every step in this
single module (and testing it) makes that impossible.

Pipeline for a raw MRI upload (same steps v1 used to build model/cropped):
  decode -> resize to 128x128 -> crop to the brain (largest Otsu contour)
  -> resize to 50x50 -> scale to [0, 1]
Images in model/cropped are already cropped, so training only needs the last two steps.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import params

PADDING = 3


class InvalidImageError(ValueError):
    """Raised when bytes cannot be decoded as an image."""


def decode_image(data: bytes) -> np.ndarray:
    """Bytes (jpg/png/...) -> BGR uint8 array."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise InvalidImageError("Could not read the file as an image (use JPG or PNG).")
    return img


def crop_brain(img_bgr: np.ndarray) -> np.ndarray:
    """
    Crop to the brain: Otsu threshold, largest external contour, small padding.
    Same idea as v1's mask.crop_img, but safe at the image edges and when no
    contour is found (returns the whole image instead of crashing).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return img_bgr
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w < 10 or h < 10:
        return img_bgr
    y0, y1 = max(0, y - PADDING), min(img_bgr.shape[0], y + h + PADDING)
    x0, x1 = max(0, x - PADDING), min(img_bgr.shape[1], x + w + PADDING)
    return img_bgr[y0:y1, x0:x1]


def to_model_input(img_bgr: np.ndarray, size: int | None = None) -> np.ndarray:
    """Cropped BGR image -> float32 array (size, size, 3) scaled to [0, 1]."""
    size = size or params()["image"]["model_size"]
    resized = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    return resized.astype("float32") / 255.0


def prepare_upload(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """
    Full pipeline for a raw upload.
    Returns (model input of shape (1, 50, 50, 3), cropped BGR image for display).
    """
    canvas = params()["image"]["crop_canvas"]
    img = decode_image(data)
    img = cv2.resize(img, (canvas, canvas), interpolation=cv2.INTER_AREA)
    cropped = crop_brain(img)
    return to_model_input(cropped)[None, ...], cropped


def image_stats(x: np.ndarray) -> dict:
    """Simple input statistics used for drift monitoring."""
    return {"mean_intensity": float(np.mean(x)), "std_intensity": float(np.std(x))}
