"""
Calibrate the "is this a brain MRI?" check and save artifacts/input_check.json.

Run from the v2/ folder (after training, with artifacts/model.keras in place):
    python scripts/calibrate_input_check.py
Try your own images too (e.g. a screenshot):
    python scripts/calibrate_input_check.py --try ~/Desktop/timetable.png

How the cutoffs are set
  - features + brightness + colour stats are fitted on the TRAIN split
  - each cutoff keeps 99.5% of the VALIDATION MRIs (plus a small safety margin)
  - the TEST split is then pushed through the real upload pipeline to report how
    many genuine MRIs would be wrongly rejected, and synthetic non-MRI images
    (timetable, text page, noise, ...) show what gets caught
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from brainmri.config import MODEL_PATH, params, path  # noqa: E402
from brainmri.data import load_split  # noqa: E402
from brainmri.input_check import (INPUT_CHECK_PATH, InputChecker, brightness,  # noqa: E402
                                  colour_fraction, feature_model, fit_gaussian,
                                  mahalanobis, synthetic_non_mri)
from brainmri.preprocess import prepare_upload  # noqa: E402

KEEP = 0.995          # share of real validation MRIs each check must let through
MARGIN = 1.10         # extra room on the feature-distance cutoff
BRIGHT_MARGIN = 0.05
MIN_COLOUR_CUTOFF = 0.02


def _r(arr) -> list:
    """Round a numpy array to 7 significant digits for a compact JSON file."""
    return np.vectorize(lambda v: float(f"{v:.7g}"))(np.asarray(arr, dtype="float64")).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--try", dest="try_paths", nargs="*", default=[], help="image files to test")
    args = ap.parse_args()

    from tensorflow import keras

    p = params()
    splits = pd.read_csv(path(p["data"]["splits_file"]))
    source = path(p["data"]["source_dir"])
    print("Loading images ...")
    x_tr, y_tr = load_split(splits, source, "train")
    x_va, _ = load_split(splits, source, "val")

    model = keras.models.load_model(MODEL_PATH, compile=False)
    fm = feature_model(model)
    f_tr = fm.predict(x_tr, batch_size=256, verbose=0)
    f_va = fm.predict(x_va, batch_size=256, verbose=0)

    means, precision = fit_gaussian(f_tr, y_tr)
    d_va = mahalanobis(f_va, means, precision)
    x_all = np.concatenate([x_tr, x_va])
    bright = brightness(x_all)
    thresholds = {
        "max_feature_distance": float(np.quantile(d_va, KEEP) * MARGIN),
        "max_colour_fraction": float(max(np.quantile(colour_fraction(x_all), KEEP), MIN_COLOUR_CUTOFF)),
        "min_brightness": float(max(np.quantile(bright, 1 - KEEP) - BRIGHT_MARGIN, 0.0)),
        "max_brightness": float(min(np.quantile(bright, KEEP) + BRIGHT_MARGIN, 1.0)),
    }
    reference = {"thresholds": thresholds, "feature_means": _r(means), "feature_precision": _r(precision)}

    checker = InputChecker(model, reference)

    # Real test MRIs through the SAME pipeline as a live upload (decode, resize, crop)
    test_files = splits[splits.split == "test"].file
    x_te = np.concatenate([prepare_upload((source / f).read_bytes())[0] for f in test_files])
    test_pass = checker.passes(checker.scores(x_te))
    val_pass = checker.passes(checker.scores(x_va))

    print("\nSynthetic non-MRI images:")
    caught = 0
    fakes = synthetic_non_mri()
    for name, data in fakes.items():
        res = checker.check(prepare_upload(data)[0])
        caught += not res.ok
        print(f"  {'REJECTED' if not res.ok else 'passed  '}  {name:28s} {res.scores}")

    samples = sorted((ROOT / "api" / "static" / "samples").glob("*.jpg"))
    print("\nDemo sample MRIs (should all pass):")
    for s in samples:
        res = checker.check(prepare_upload(s.read_bytes())[0])
        print(f"  {'passed  ' if res.ok else 'REJECTED'}  {s.name:28s} {res.scores}")

    reference["summary"] = {
        "method": "colour + brightness + Mahalanobis distance on the model's penultimate features",
        "validation_mris_accepted": round(float(val_pass.mean()), 4),
        "test_mris_accepted": round(float(test_pass.mean()), 4),
        "synthetic_non_mri_rejected": f"{caught}/{len(fakes)}",
        "thresholds": {k: round(v, 4) for k, v in thresholds.items()},
    }
    INPUT_CHECK_PATH.write_text(json.dumps(reference))
    print(f"\nThresholds: {reference['summary']['thresholds']}")
    print(f"Real MRIs accepted: validation {val_pass.mean():.1%}, test {test_pass.mean():.1%} "
          f"({int((~test_pass).sum())} of {len(test_pass)} test scans would be rejected)")
    print(f"Synthetic non-MRIs rejected: {caught}/{len(fakes)}")
    print(f"Saved {INPUT_CHECK_PATH.relative_to(ROOT)}")

    for tp in args.try_paths:
        res = checker.check(prepare_upload(Path(tp).expanduser().read_bytes())[0])
        print(f"\n{tp}: {'ACCEPTED as an MRI' if res.ok else 'REJECTED'} {res.scores}")
        for reason in res.reasons:
            print("   -", reason)


if __name__ == "__main__":
    main()
