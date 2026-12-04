"""
Step 2: train a model and track the experiment in MLflow.

    python scripts/train.py                      # baseline (v1 architecture)
    python scripts/train.py --arch augmented     # with data augmentation
    python scripts/train.py --arch augmented --promote   # also make it the served model

Every run logs its parameters, per-epoch metrics, test metrics, a confusion matrix,
Grad-CAM examples and the model itself to MLflow (view with: mlflow ui).
--promote copies the model to artifacts/ (what the API serves) and registers it in the
MLflow Model Registry.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tensorflow import keras  # noqa: E402

from brainmri import __version__  # noqa: E402
from brainmri.config import ARTIFACTS, MODEL_CARD, MODEL_PATH, REFERENCE_STATS, ROOT, params, path  # noqa: E402
from brainmri.data import load_split  # noqa: E402
from brainmri.gradcam import gradcam_heatmap, overlay  # noqa: E402
from brainmri.metrics import classification_metrics, confusion_matrix_figure, threshold_for_recall  # noqa: E402
from brainmri.model import build_model  # noqa: E402


class MlflowEpochLogger(keras.callbacks.Callback):
    """Log every epoch's metrics to MLflow (loss, accuracy, AUC, ... for train and val)."""

    def on_epoch_end(self, epoch, logs=None):
        mlflow.log_metrics({k: float(v) for k, v in (logs or {}).items()}, step=epoch)


def gradcam_examples(model, X, y, prob, n=6):
    """A grid of test scans with Grad-CAM overlays, for a quick visual sanity check."""
    idx = list(np.where(y == 1)[0][: n // 2]) + list(np.where(y == 0)[0][: n // 2])
    fig, axes = plt.subplots(1, len(idx), figsize=(2.2 * len(idx), 2.6))
    for ax, i in zip(np.atleast_1d(axes), idx):
        img = (X[i] * 255).astype("uint8")
        over = overlay(img, gradcam_heatmap(model, X[i : i + 1]), out_size=128)
        ax.imshow(cv2.cvtColor(over, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{'tumor' if y[i] else 'no tumor'}\np={prob[i]:.2f}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    return fig


def main() -> None:
    cfg = params()
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default=cfg["train"]["arch"], choices=["baseline", "augmented"])
    ap.add_argument("--epochs", type=int, default=cfg["train"]["epochs"])
    ap.add_argument("--promote", action="store_true",
                    help="save as the served model (artifacts/) and register it in MLflow")
    args = ap.parse_args()

    splits_file = path(cfg["data"]["splits_file"])
    if not splits_file.exists():
        sys.exit("No data/splits.csv yet. Run first:  python scripts/prepare_data.py")
    splits = pd.read_csv(splits_file)
    source = path(cfg["data"]["source_dir"])
    X_tr, y_tr = load_split(splits, source, "train")
    X_va, y_va = load_split(splits, source, "val")
    X_te, y_te = load_split(splits, source, "test")
    print(f"train {len(y_tr)} · val {len(y_va)} · test {len(y_te)} images")

    keras.utils.set_random_seed(cfg["data"]["seed"])
    t = cfg["train"]
    threshold_setting = t["threshold"]

    os.chdir(ROOT)  # keep mlflow.db and mlruns/ inside v2/
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    with mlflow.start_run(run_name=args.arch) as run:
        mlflow.set_tags({"arch": args.arch, "code_version": __version__,
                         "split": "group-aware (near-duplicates kept together)"})
        mlflow.log_params({
            "arch": args.arch, "epochs_max": args.epochs, "batch_size": t["batch_size"],
            "learning_rate": t["learning_rate"], "patience": t["patience"],
            "threshold_setting": threshold_setting, "target_recall": t["target_recall"],
            "image_size": cfg["image"]["model_size"],
            "n_train": len(y_tr), "n_val": len(y_va), "n_test": len(y_te),
            "near_duplicate_hamming": cfg["data"]["near_duplicate_hamming"],
            "seed": cfg["data"]["seed"],
        })
        mlflow.log_artifact(str(splits_file), "data")
        report = ARTIFACTS / "data_report.json"
        if report.exists():
            mlflow.log_artifact(str(report), "data")

        model = build_model(args.arch, cfg["image"]["model_size"], t["learning_rate"])
        start = time.time()
        history = model.fit(
            X_tr, y_tr, validation_data=(X_va, y_va), epochs=args.epochs,
            batch_size=t["batch_size"], verbose=2,
            callbacks=[
                keras.callbacks.EarlyStopping(monitor="val_auc", mode="max",
                                              patience=t["patience"], restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                  patience=4, min_lr=1e-5),
                MlflowEpochLogger(),
            ],
        )
        mlflow.log_metric("train_seconds", time.time() - start)
        mlflow.log_metric("epochs_trained", len(history.history["loss"]))

        # Decision threshold: chosen on validation data only (the test set stays untouched)
        val_prob = model.predict(X_va, verbose=0).ravel()
        if str(threshold_setting).lower() == "auto":
            threshold = threshold_for_recall(y_va, val_prob, t["target_recall"])
        else:
            threshold = float(threshold_setting)
        mlflow.log_metric("decision_threshold", threshold)
        print(f"Decision threshold: {threshold:.4f}")

        results = {}
        for name, X, y in [("val", X_va, y_va), ("test", X_te, y_te)]:
            prob = val_prob if name == "val" else model.predict(X, verbose=0).ravel()
            m = classification_metrics(y, prob, threshold)
            results[name] = m
            mlflow.log_metrics({f"{name}_{k}": v for k, v in m.items()})
            fig = confusion_matrix_figure(m, f"{args.arch} · {name}")
            mlflow.log_figure(fig, f"plots/confusion_matrix_{name}.png")
            plt.close(fig)
            if name == "test":
                fig = gradcam_examples(model, X, y, prob)
                mlflow.log_figure(fig, "plots/gradcam_examples.png")
                plt.close(fig)
                test_prob = prob

        # Log the model in MLflow's model format (with its input/output signature)
        signature = infer_signature(X_te[:5], model.predict(X_te[:5], verbose=0))
        model_info = mlflow.keras.log_model(model, name="model", signature=signature)

        m = results["test"]
        print(f"\nTEST  accuracy {m['accuracy']:.3f} · precision {m['precision']:.3f} · "
              f"recall {m['recall_sensitivity']:.3f} · specificity {m['specificity']:.3f} · "
              f"AUC {m['roc_auc']:.3f}  (TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']})")
        print(f"MLflow run: {run.info.run_id}")

        if args.promote:
            ARTIFACTS.mkdir(exist_ok=True)
            model.save(MODEL_PATH)
            card = {
                "model_version": f"{__version__}+{run.info.run_id[:8]}",
                "mlflow_run_id": run.info.run_id,
                "arch": args.arch,
                "trained_at": time.strftime("%Y-%m-%d %H:%M"),
                "input": "50x50 RGB, pixels scaled to [0,1], brain-cropped (see brainmri/preprocess.py)",
                "threshold": round(threshold, 4),
                "threshold_rule": f"highest threshold with validation recall >= {t['target_recall']}"
                                  if str(threshold_setting).lower() == "auto" else "fixed",
                "data": {"train": len(y_tr), "val": len(y_va), "test": len(y_te),
                         "split": "group-aware: near-duplicate scans never cross splits"},
                "test_metrics": {k: round(v, 4) if isinstance(v, float) else v
                                 for k, v in m.items()},
                "intended_use": "Portfolio / education demo. Not a medical device; "
                                "never use for diagnosis.",
            }
            MODEL_CARD.write_text(json.dumps(card, indent=2))
            # reference statistics for drift monitoring
            ref = {
                "mean_intensity": [float(v) for v in np.mean(X_tr, axis=(1, 2, 3))],
                "tumor_probability": [float(v) for v in test_prob],
                "positive_rate": float(np.mean(test_prob >= threshold)),
            }
            REFERENCE_STATS.write_text(json.dumps(ref))
            try:
                result = mlflow.register_model(model_info.model_uri,
                                               cfg["mlflow"]["registered_model"])
                print(f"Registered as {result.name} version {result.version}")
            except Exception as exc:  # registry is optional; never block promotion
                print(f"(Model registry skipped: {exc})")
            print(f"Promoted: {MODEL_PATH.relative_to(ROOT)} + {MODEL_CARD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
