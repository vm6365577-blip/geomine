"""Step 1.8: sanity checks on the grid, labels and inventory. Run: pytest -q"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.geomine import grid as gridmod

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data/processed/labels.parquet").exists(),
                                reason="run `make data` first")


@pytest.fixture(scope="module")
def g():
    return gridmod.load()


def test_locate_roundtrip(g):
    # A cell centre must map back to its own row/col; this catches off-by-one origin bugs.
    s = g.sample(1000, random_state=0)
    r, c = gridmod.locate(g.attrs["x0"], g.attrs["y0"], s.x.values, s.y.values, g.attrs["cell_m"])
    assert (r == s.row.values).all() and (c == s.col.values).all()


def test_grid_is_metric_and_unique(g):
    assert g.cell_id.is_unique
    assert g.attrs["cell_m"] == 2000
    dx = np.diff(np.sort(g.x.unique()))
    assert np.allclose(dx, 2000)  # metres, not degrees


def test_known_towns_are_on_grid(g):
    # Cloncurry and Tennant Creek, the two places the brief asks about
    from pyproj import Transformer
    t = Transformer.from_crs(gridmod.GEO, gridmod.CRS, always_xy=True)
    for lon, lat in [(140.50, -20.70), (134.19, -19.65)]:
        x, y = t.transform(lon, lat)
        r, c = gridmod.locate(g.attrs["x0"], g.attrs["y0"], x, y)
        assert ((g.row == r) & (g.col == c)).any()


def test_labels_align_with_grid(g):
    lab = pd.read_parquet(ROOT / "data/processed/labels.parquet")
    dep = pd.read_parquet(ROOT / "data/interim/deposits_iocg.parquet")
    assert len(lab) == len(g) and set(lab.cell_id) == set(g.cell_id)
    assert lab.label.sum() == dep.cell_id.nunique() <= len(dep)
    assert lab.n_deposits.sum() == len(dep)


def test_inventory_separates_ga_maps():
    inv = pd.read_csv(ROOT / "reports/inventory.csv")
    ga = inv[inv.role == "ga_baseline"]
    feat = inv[inv.role == "feature"]
    assert len(ga) == 10 and ga.layer.str.startswith("IOCG_").all()
    assert not feat.layer.str.startswith("IOCG_").any()  # leakage rule 1
    assert set(feat.component) == {"source", "energy", "pathway", "deposition"}
