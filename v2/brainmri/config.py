"""Load params.yaml and resolve paths relative to the v2/ folder."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]          # .../v2
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.keras"
MODEL_CARD = ARTIFACTS / "model_card.json"
REFERENCE_STATS = ARTIFACTS / "reference_stats.json"


@lru_cache
def params() -> dict:
    with open(ROOT / "params.yaml") as f:
        return yaml.safe_load(f)


def path(relative: str) -> Path:
    """Resolve a path from params.yaml relative to the v2 folder."""
    return (ROOT / relative).resolve()
