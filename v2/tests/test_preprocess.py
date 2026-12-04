"""The shared preprocessing is the contract between training and serving."""
import cv2
import numpy as np
import pytest

from brainmri.preprocess import InvalidImageError, crop_brain, prepare_upload, to_model_input
from conftest import ROOT

SAMPLE = ROOT / "api" / "static" / "samples" / "tumor_1.jpg"


def test_model_input_is_scaled_0_to_1():
    img = cv2.imread(str(SAMPLE))
    x = to_model_input(img)
    assert x.shape == (50, 50, 3) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0   # v1's serving bug fed 0-255 here


def test_prepare_upload_shapes():
    x, cropped = prepare_upload(SAMPLE.read_bytes())
    assert x.shape == (1, 50, 50, 3) and x.max() <= 1.0
    assert cropped.ndim == 3


def test_crop_handles_blank_image():
    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    assert crop_brain(blank).shape == blank.shape      # no crash, returns whole image


def test_crop_finds_bright_region():
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.circle(img, (64, 64), 30, (200, 200, 200), -1)
    h, w = crop_brain(img).shape[:2]
    assert 55 <= h <= 70 and 55 <= w <= 70


def test_invalid_bytes_rejected():
    with pytest.raises(InvalidImageError):
        prepare_upload(b"definitely not an image")
