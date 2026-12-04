"""
Send held-out test images to the running API, to generate monitoring data.

    python scripts/simulate_traffic.py                 # 150 normal requests
    python scripts/simulate_traffic.py --darken 0.5    # simulate a scanner change (drift)
    python scripts/simulate_traffic.py --url https://YOUR-SERVICE.run.app

Then run:  python monitoring/drift_report.py
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brainmri.config import params, path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("-n", type=int, default=150)
    ap.add_argument("--darken", type=float, default=1.0,
                    help="multiply pixel brightness (e.g. 0.5) to simulate drift")
    args = ap.parse_args()

    cfg = params()["data"]
    test = pd.read_csv(path(cfg["splits_file"])).query("split == 'test'")
    files = random.Random(0).sample(list(test.file), min(args.n, len(test)))
    source = path(cfg["source_dir"])
    ok = 0
    with httpx.Client(timeout=60) as client:
        for f in files:
            img = cv2.imread(str(source / f))
            img = cv2.convertScaleAbs(img, alpha=args.darken, beta=0)
            _, buf = cv2.imencode(".jpg", img)
            r = client.post(f"{args.url}/predict", params={"explain": "false"},
                            files={"file": ("scan.jpg", buf.tobytes(), "image/jpeg")})
            ok += r.status_code == 200
    print(f"Sent {len(files)} requests to {args.url}: {ok} succeeded")


if __name__ == "__main__":
    main()
