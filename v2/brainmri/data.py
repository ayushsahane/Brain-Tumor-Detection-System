"""
Leak-free dataset split.

The public brain-MRI datasets contain many duplicate and near-duplicate scans (the
same image saved twice, or slightly altered copies). A random train/test split puts
copies of the same scan on both sides, so the test score measures memory, not skill.

Here, images whose perceptual hashes are within a small Hamming distance are joined
into one group (union-find), and every group goes entirely into train, val OR test.
Groups whose copies carry different labels are dropped as unreliable.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from .preprocess import to_model_input

LABELS = {"no": 0, "yes": 1}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


@dataclass
class SplitReport:
    images: int
    groups: int
    duplicate_groups: int
    images_in_duplicate_groups: int
    dropped_conflicting: int
    counts: dict


def scan_images(source: Path) -> pd.DataFrame:
    rows = []
    for cls, label in LABELS.items():
        folder = source / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing folder: {folder}")
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in IMAGE_EXT:
                continue
            try:
                with Image.open(p) as im:
                    h = imagehash.phash(im.convert("L"))
            except Exception:
                continue  # unreadable file
            rows.append({"file": f"{cls}/{p.name}", "label": label,
                         "phash": np.array(h.hash, dtype=bool).flatten()})
    if not rows:
        raise ValueError(f"No images found in {source}")
    return pd.DataFrame(rows)


def group_near_duplicates(hashes: np.ndarray, max_distance: int) -> np.ndarray:
    """Union-find over all pairs within max_distance. Returns a group id per image."""
    n = len(hashes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n - 1):
        dist = (hashes[i + 1:] != hashes[i]).sum(axis=1)
        for j in np.nonzero(dist <= max_distance)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[b] = a
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([remap[r] for r in roots])


def make_splits(source: Path, max_distance: int, val_fraction: float,
                test_fraction: float, seed: int) -> tuple[pd.DataFrame, SplitReport]:
    df = scan_images(source)
    df["group"] = group_near_duplicates(np.stack(df.phash.to_numpy()), max_distance)

    # Drop groups that contain both labels (contradictory duplicates)
    label_counts = df.groupby("group")["label"].nunique()
    conflicting = label_counts[label_counts > 1].index
    dropped = int(df.group.isin(conflicting).sum())
    df = df[~df.group.isin(conflicting)].copy()

    # Stratified group split: per class, shuffle groups and fill test, then val, then train
    rng = random.Random(seed)
    split_of_group: dict[int, str] = {}
    for label in sorted(df.label.unique()):
        sub = df[df.label == label]
        sizes = sub.groupby("group").size().to_dict()
        groups = sorted(sizes)
        rng.shuffle(groups)
        total = len(sub)
        targets = [("test", test_fraction * total), ("val", val_fraction * total)]
        filled = {"test": 0, "val": 0}
        for g in groups:
            for name, target in targets:
                if filled[name] < target:
                    split_of_group[g] = name
                    filled[name] += sizes[g]
                    break
            else:
                split_of_group[g] = "train"
    df["split"] = df.group.map(split_of_group)

    sizes = df.groupby("group").size()
    report = SplitReport(
        images=len(df) + dropped,
        groups=int(df.group.nunique()),
        duplicate_groups=int((sizes > 1).sum()),
        images_in_duplicate_groups=int(sizes[sizes > 1].sum()),
        dropped_conflicting=dropped,
        counts={s: {"no": int(((df.split == s) & (df.label == 0)).sum()),
                    "yes": int(((df.split == s) & (df.label == 1)).sum())}
                for s in ("train", "val", "test")},
    )
    return df.drop(columns="phash"), report


def load_split(splits: pd.DataFrame, source: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one split as (X float32 in [0,1], y int) using the shared preprocessing."""
    part = splits[splits.split == split]
    X, y = [], []
    for f, label in zip(part.file, part.label):
        img = cv2.imread(str(source / f), cv2.IMREAD_COLOR)
        if img is None:
            continue
        X.append(to_model_input(img))
        y.append(label)
    return np.stack(X), np.array(y, dtype="int32")
