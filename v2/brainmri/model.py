"""CNN architectures. Built with the functional API so Grad-CAM can reach the last conv layer."""
from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

LAST_CONV = "last_conv"


def build_model(arch: str = "baseline", size: int = 50, learning_rate: float = 1e-3) -> keras.Model:
    """
    baseline : the exact v1 architecture (2 conv blocks + dense), for a fair comparison.
    augmented: same backbone + random flips/rotations/contrast during training (inactive
               at prediction time) and batch normalisation, to generalise better.
    """
    inputs = keras.Input(shape=(size, size, 3), name="image")
    x = inputs
    if arch == "augmented":
        x = layers.RandomFlip("horizontal")(x)
        x = layers.RandomRotation(0.08)(x)
        x = layers.RandomZoom(0.1)(x)
        x = layers.RandomContrast(0.15)(x)
    elif arch != "baseline":
        raise ValueError(f"Unknown arch: {arch}")

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    if arch == "augmented":
        x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu", name=LAST_CONV)(x)
    if arch == "augmented":
        x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3))(x)
    outputs = layers.Dense(1, activation="sigmoid", name="tumor_probability")(x)

    model = keras.Model(inputs, outputs, name=f"brain_tumor_cnn_{arch}")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc"),
                 keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")],
    )
    return model
