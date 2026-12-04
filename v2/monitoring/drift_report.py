"""
Monitoring: is live traffic still like the data the model was trained on?

    python monitoring/drift_report.py                    # reads logs/predictions.jsonl
    python monitoring/drift_report.py --log other.jsonl

Compares the API's prediction log with artifacts/reference_stats.json (saved at
training time) using the Population Stability Index (PSI):
    PSI < 0.10  stable · 0.10-0.25  moderate shift · > 0.25  significant shift
It checks input brightness (a scanner or preprocessing change shows up here first),
the distribution of predicted probabilities, the share of "tumor" predictions and
latency. Writes monitoring/drift_report.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brainmri.config import MODEL_CARD, REFERENCE_STATS  # noqa: E402

MIN_SAMPLES = 100


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using quantile bins of the reference distribution."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(min(reference.min(), current.min()), max(reference.max(), current.max()), bins + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def load_records(log_path: Path) -> list[dict]:
    """
    Accepts the API's JSON-lines log, or a Cloud Run log export made with:
      gcloud logging read 'jsonPayload.event="prediction"' --format=json > cloud_logs.json
    """
    text = log_path.read_text().strip()
    if text.startswith("["):                                  # Cloud Logging export
        entries = [e.get("jsonPayload", {}) for e in json.loads(text)]
        records = sorted(entries, key=lambda r: r.get("ts", ""))
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [r for r in records if r.get("event") == "prediction"]


def status(value: float) -> str:
    return "🟢 stable" if value < 0.10 else ("🟡 moderate shift" if value < 0.25 else "🔴 significant shift")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(ROOT / "logs" / "predictions.jsonl"))
    args = ap.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        sys.exit(f"No prediction log at {log_path}. Send some predictions to the API first "
                 "(e.g. python scripts/simulate_traffic.py).")
    records = load_records(log_path)
    if not records:
        sys.exit("The log has no predictions yet.")
    ref = json.loads(REFERENCE_STATS.read_text())
    card = json.loads(MODEL_CARD.read_text()) if MODEL_CARD.exists() else {}

    cur_int = np.array([r["mean_intensity"] for r in records])
    cur_prob = np.array([r["tumor_probability"] for r in records])
    latency = np.array([r["latency_ms"] for r in records])
    threshold = card.get("threshold", 0.5)
    bins = 10 if len(records) >= 200 else 5      # fewer bins = less noise on small samples
    psi_int = psi(np.array(ref["mean_intensity"]), cur_int, bins)
    psi_prob = psi(np.array(ref["tumor_probability"]), cur_prob, bins)
    pos_now = float(np.mean(cur_prob >= threshold))

    lines = [
        "# Model monitoring report", "",
        f"- Predictions analysed: **{len(records)}** "
        f"({records[0]['ts']} to {records[-1]['ts']})",
        f"- Model version: `{records[-1].get('model_version', '?')}`", "",
        "| Check | Reference | Live | PSI | Status |", "|---|---|---|---|---|",
        f"| Input brightness (mean pixel) | {np.mean(ref['mean_intensity']):.3f} | {cur_int.mean():.3f} "
        f"| {psi_int:.3f} | {status(psi_int)} |",
        f"| Predicted tumor probability | {np.mean(ref['tumor_probability']):.3f} | {cur_prob.mean():.3f} "
        f"| {psi_prob:.3f} | {status(psi_prob)} |",
        f"| Share predicted 'tumor' | {ref['positive_rate']:.1%} | {pos_now:.1%} | – | – |",
        f"| Latency p50 / p95 | – | {np.percentile(latency, 50):.0f} / {np.percentile(latency, 95):.0f} ms | – | – |",
        "",
    ]
    if len(records) < MIN_SAMPLES:
        lines.append(f"> ⚠️ Only {len(records)} predictions: PSI is unreliable below {MIN_SAMPLES}.")
    if max(psi_int, psi_prob) >= 0.25:
        lines.append("> 🔴 **Action:** live data differs from training data. Check the image source / "
                     "preprocessing, collect labelled examples and retrain before trusting predictions.")
    report = "\n".join(lines)
    out = ROOT / "monitoring" / "drift_report.md"
    out.write_text(report + "\n")
    print(report)
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
