"""
Step 1: build the leak-free train / val / test split.

    python scripts/prepare_data.py

Writes data/splits.csv (which image belongs to which split) and
artifacts/data_report.json (how many duplicates were found).
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brainmri.config import ARTIFACTS, params, path  # noqa: E402
from brainmri.data import make_splits  # noqa: E402


def main() -> None:
    cfg = params()["data"]
    source = path(cfg["source_dir"])
    print(f"Scanning {source} ...")
    splits, report = make_splits(source, cfg["near_duplicate_hamming"], cfg["val_fraction"],
                                 cfg["test_fraction"], cfg["seed"])
    out = path(cfg["splits_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(out, index=False)
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "data_report.json").write_text(json.dumps(asdict(report), indent=2))

    print(f"  {report.images} images -> {report.groups} unique scan groups")
    print(f"  {report.images_in_duplicate_groups} images are near-duplicates "
          f"(in {report.duplicate_groups} groups); each group stays in ONE split")
    print(f"  dropped {report.dropped_conflicting} images whose duplicates had conflicting labels")
    for s, c in report.counts.items():
        print(f"  {s:<5}  no={c['no']:<4} yes={c['yes']:<4} total={c['no'] + c['yes']}")
    print(f"Saved {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


if __name__ == "__main__":
    main()
