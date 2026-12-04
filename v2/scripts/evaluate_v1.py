"""
Compare the original v1 model on v2's test split, two ways:

  1. "as trained"  - pixels scaled to [0, 1], the way v1 was trained
  2. "as served"   - raw 0-255 pixels, the way v1's app and evaluation code fed it

    python scripts/evaluate_v1.py

Caveat: v1 was trained on a random split of the SAME image pool, so many of these
test images (or their near-duplicates) were in v1's training data. Its scores here
are therefore optimistic; they cannot be compared fairly with v2's.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from tensorflow import keras  # noqa: E402

from brainmri.config import ROOT, params, path  # noqa: E402
from brainmri.data import load_split  # noqa: E402
from brainmri.metrics import classification_metrics  # noqa: E402

V1_MODEL = ROOT.parent / "model" / "models" / "test_model_0.keras"   # the model v1's app loads


def main() -> None:
    cfg = params()
    splits = pd.read_csv(path(cfg["data"]["splits_file"]))
    X, y = load_split(splits, path(cfg["data"]["source_dir"]), "test")
    model = keras.models.load_model(V1_MODEL, compile=False)
    print(f"v1 model: {V1_MODEL.relative_to(ROOT.parent)}  ·  {len(y)} test images\n")
    for label, data in [("as trained (0-1 pixels)", X), ("as served by v1 app (0-255 pixels)", X * 255.0)]:
        m = classification_metrics(y, model.predict(data, verbose=0).ravel(), 0.5)
        print(f"{label:<36} accuracy {m['accuracy']:.3f}  recall {m['recall_sensitivity']:.3f}  "
              f"specificity {m['specificity']:.3f}  AUC {m['roc_auc']:.3f}")
    print("\n(Optimistic: v1 saw many of these scans during its own training.)")


if __name__ == "__main__":
    main()
