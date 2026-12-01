"""Part 2 checks: the feature table is clean and never contains GA's potential maps."""
from pathlib import Path

import pandas as pd
import pytest

from src.geomine import features as F

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data/processed/features.parquet").exists(),
                                reason="run `make data` first")


@pytest.fixture(scope="module")
def tables():
    return pd.read_parquet(ROOT / "data/processed/features.parquet"), pd.read_parquet(ROOT / "data/processed/ga_maps.parquet")


def test_saved_tables_pass_validation(tables):
    f, ga = tables
    F.validate(f, ga, len(f))


def test_validate_rejects_ga_map_as_feature(tables):
    f, ga = tables
    bad = f.assign(ga_comprehensive_final=ga.ga_comprehensive_final)
    with pytest.raises(ValueError, match="leakage"):
        F.validate(bad, ga, len(f))


def test_validate_rejects_unscaled_values(tables):
    f, ga = tables
    col = next(c for c in f.columns if c.startswith("pathway__P1"))
    bad = f.assign(**{col: f[col] * 1000})  # forgot to divide GA's 0-1000 integers
    with pytest.raises(ValueError, match="range"):
        F.validate(bad, ga, len(f))


def test_feature_rows_match_labels(tables):
    f, _ = tables
    lab = pd.read_parquet(ROOT / "data/processed/labels.parquet")
    assert (f.cell_id.values == lab.cell_id.values).all()  # same order, so models can join by position


def test_binary_proxy_becomes_cell_share(tables):
    # Area averaging turns a 0/1000 proxy into fractions; nearest-neighbour would leave only 0 and 1.
    f, _ = tables
    p1 = f[next(c for c in f.columns if c.startswith("pathway__P1"))]
    assert ((p1 > 0) & (p1 < 1)).mean() > 0.05
