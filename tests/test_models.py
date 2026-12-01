"""Part 3 checks: metric maths, the baseline recipe, PU masking and fold separation."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.geomine import models as M
from src.geomine import validate as V

ROOT = Path(__file__).resolve().parents[1]


def test_capture_rate_on_toy_data():
    score = np.arange(100)[::-1].astype(float)  # cell 0 scores highest
    y = np.zeros(100, int)
    y[[0, 5, 50, 99]] = 1
    assert V.capture_at(score, y, 0.10) == 0.5   # cells 0 and 5 are in the top 10
    assert V.capture_at(score, y, 1.00) == 1.0


def test_random_scores_capture_about_their_area():
    rng = np.random.default_rng(1)
    y = (rng.random(200_000) < 0.01).astype(int)
    assert abs(V.capture_at(rng.random(200_000), y, 0.10) - 0.10) < 0.02


def test_ties_do_not_favour_positives():
    # A constant score must not "capture" positives just because they sort first.
    y = np.r_[np.ones(10, int), np.zeros(990, int)]
    assert V.capture_at(np.zeros(1000), y, 0.10) < 0.4


def test_baseline_is_multiplicative():
    full = pd.DataFrame({k: [1.0] for k in M.COMPONENTS})
    missing_one = full.assign(energy=0.0)
    assert M.baseline_score(full).iloc[0] == pytest.approx(100)
    # One absent ingredient drags the score far down; an additive mean would give 75.
    assert M.baseline_score(missing_one).iloc[0] < 35


def test_training_mask_drops_only_unlabelled_neighbours():
    g = pd.DataFrame({"row": [0, 0, 0, 0], "col": [0, 1, 2, 9]})
    y = np.array([1, 0, 0, 0])
    keep = M.training_mask(g, y)
    assert keep.tolist() == [True, False, False, True]  # cols 1-2 are within 2 cells of the deposit


def test_monotone_model_never_lowers_score_when_a_proxy_increases():
    rng = np.random.default_rng(0)
    X = rng.random((3000, 4))
    # Label noise that rewards LOW values of column 1; an unconstrained model would learn that.
    y = ((X[:, 0] > 0.7) | (X[:, 1] < 0.05)).astype(int)
    m = M.make_hgb_mono().fit(X, y)
    base = X[:200].copy()
    for j in range(X.shape[1]):
        up = base.copy()
        up[:, j] = np.minimum(up[:, j] + 0.3, 1)
        assert (m.predict_proba(up)[:, 1] >= m.predict_proba(base)[:, 1] - 1e-9).all()


def test_training_rows_ignore_test_fold_labels():
    # A test-fold deposit right next to the training block must not hide training cells.
    g = pd.DataFrame({"row": [0] * 6, "col": [0, 1, 2, 3, 4, 5]})
    y = np.array([0, 0, 0, 0, 0, 1])  # deposit at col 5 sits in the test fold
    tr = np.array([0, 1, 2, 3])
    assert V.training_rows(g, y, tr).tolist() == [0, 1, 2, 3]  # col 3 is 2 cells away but kept
    y[0] = 1  # a training deposit still hides its own unlabelled neighbours
    assert V.training_rows(g, y, tr).tolist() == [0, 3]


def test_feature_columns_drop_duplicate_layer():
    f = pd.DataFrame(columns=["cell_id", "source__S4_x", "deposition__T1A_x", "pathway__P1_x"])
    assert M.feature_columns(f) == ["source__S4_x", "pathway__P1_x"]


@pytest.mark.skipif(not (ROOT / "data/processed/features.parquet").exists(), reason="run `make data` first")
def test_spatial_folds_never_share_a_block():
    from src.geomine import grid as gridmod
    g = gridmod.load()
    y = pd.read_parquet(ROOT / "data/processed/labels.parquet").label.to_numpy()
    block = (g.x // V.BLOCK_M).astype(int).astype(str) + "_" + (g.y // V.BLOCK_M).astype(int).astype(str)
    for tr, te in V.folds(g, y):
        assert not set(block.iloc[tr]) & set(block.iloc[te])
