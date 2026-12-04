"""
Grad-CAM: which parts of the scan pushed the model towards its answer.

It takes the gradient of the tumor probability with respect to the last convolutional
feature maps, weights each map by its average gradient, and keeps the positive part.
Bright areas in the heatmap influenced the prediction most. It is an explanation aid,
not a tumor segmentation.
"""
from __future__ import annotations

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

from .model import LAST_CONV


def _grad_model(model: keras.Model) -> keras.Model:
    """Outputs the last conv feature maps and the input to the final dense layer."""
    final = model.layers[-1]
    return keras.Model(model.inputs[0], [model.get_layer(LAST_CONV).output, final.input])


def logit(model: keras.Model, x: np.ndarray) -> np.ndarray:
    """Score before the sigmoid; sigmoid(logit) equals model.predict (checked in tests)."""
    final = model.layers[-1]
    _, features = _grad_model(model)(tf.convert_to_tensor(x, tf.float32), training=False)
    return (tf.matmul(features, final.kernel)[:, 0] + final.bias[0]).numpy()


def gradcam_heatmap(model: keras.Model, x: np.ndarray) -> np.ndarray:
    """
    x: (1, H, W, 3) in [0, 1]. Returns an (h, w) heatmap in [0, 1].

    Uses the LOGIT (score before the sigmoid). With the probability itself, confident
    predictions (p ~ 1.0 or 0.0) have near-zero gradients and give blank heatmaps.
    The heatmap explains the predicted class: evidence FOR a tumor when the model says
    tumor, evidence AGAINST one when it says no tumor.
    """
    final = model.layers[-1]
    kernel, bias = final.kernel, final.bias
    grad_model = _grad_model(model)
    inputs = tf.convert_to_tensor(x, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_out, features = grad_model(inputs, training=False)
        logit = tf.matmul(features, kernel)[:, 0] + bias[0]
        score = tf.where(logit >= 0, logit, -logit)      # explain the predicted class
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1)).numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.astype("float32")


def overlay(img_bgr: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4,
            out_size: int = 256) -> np.ndarray:
    """Blend a heatmap over the (cropped) scan. Returns a BGR uint8 image."""
    base = cv2.resize(img_bgr, (out_size, out_size), interpolation=cv2.INTER_AREA)
    heat = cv2.resize(heatmap, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(heat, 0, 1)), cv2.COLORMAP_JET)
    return cv2.addWeighted(heat, alpha, base, 1 - alpha, 0)
