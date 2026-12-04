"""The split must never put near-duplicates of one scan into different sets."""
import numpy as np
import pandas as pd
import pytest

from brainmri.config import params, path
from brainmri.data import group_near_duplicates

SPLITS = path(params()["data"]["splits_file"])


def test_union_find_groups_chains():
    h = np.zeros((4, 64), dtype=bool)
    h[1, :3] = True          # distance 3 from 0
    h[2, :6] = True          # distance 3 from 1, 6 from 0
    h[3, :] = True           # far from everything
    groups = group_near_duplicates(h, max_distance=4)
    assert groups[0] == groups[1] == groups[2] != groups[3]


@pytest.mark.skipif(not SPLITS.exists(), reason="run scripts/prepare_data.py first")
def test_no_group_crosses_splits():
    df = pd.read_csv(SPLITS)
    assert (df.groupby("group")["split"].nunique() == 1).all()
    assert (df.groupby("group")["label"].nunique() == 1).all()
    assert set(df.split) == {"train", "val", "test"}
