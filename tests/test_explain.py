"""Part 4 checks: contributions add up, are non-negative, and lookups/explanations are sane."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data/processed/models/gboost_mono.joblib").exists(),
                                reason="run `make all` first")


@pytest.fixture(scope="module")
def ex():
    from src.geomine.explain import Explainer
    return Explainer()


@pytest.fixture(scope="module")
def sample(ex):
    y = __import__("pandas").read_parquet(ROOT / "data/processed/labels.parquet").label.to_numpy()
    rng = np.random.default_rng(0)
    return np.r_[np.where(y == 1)[0], rng.choice(len(y), 300, replace=False)]


def test_contributions_sum_to_score(ex, sample):
    phi = ex.component_shapley(ex.X[sample])
    gap = phi.sum(axis=1) - (ex.predict(ex.X[sample]) - ex.reference_score)
    assert np.abs(gap).max() < 1e-3


def test_contributions_are_non_negative(ex, sample):
    # Monotone model + "absent = 0" reference: having an ingredient can only help.
    assert (ex.component_shapley(ex.X[sample]) >= -1e-6).all()


def test_explain_response_is_consistent(ex):
    e = ex.explain(ex.cell_index(-20.70, 140.50))
    assert abs(e["lat"] + 20.70) < 0.02 and abs(e["lon"] - 140.50) < 0.02
    assert sum(e["contributions"].values()) == pytest.approx(e["score"] - e["reference_score"], abs=0.05)
    assert 0 <= e["percentile"] <= 100 and len(e["top_drivers"]) <= 3
    drops = [d["score_falls_by_if_absent"] for d in e["driver_detail"]]
    assert drops == sorted(drops, reverse=True)
    assert e["coverage"]["confidence"] in {"high", "medium", "low"}


def test_point_outside_study_area_has_no_cell(ex):
    assert ex.cell_index(-33.87, 151.21) is None  # Sydney


def test_every_driver_has_plain_words(ex):
    from src.geomine.explain import PLAIN, code_of
    assert all(code_of(c) in PLAIN for c in ex.columns)
