"""Steps 1.6 + 1.7: IOCG deposit labels, snapped to the grid.

Filters (each count is written to reports/label_counts.csv):
  1. all deposits in Appendix A
  2. with valid coordinates
  3. principal deposit group is "Iron oxide copper-gold"
     (Appendix C subtypes: Tennant Creek-, Ernest Henry-, Olympic Dam-type)
  4. + deposits whose principal group differs but a later deposit group is IOCG
     (supergene or skarn overprints on an IOCG system, e.g. Nobles Nob)
  5. falls on a grid cell (inside GA's data footprint)
  6. one positive per cell (several deposits in a cell count once)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from . import grid as gridmod

ROOT = Path(__file__).resolve().parents[2]
XLSX = ROOT / "data/raw/149917_01_1.xlsx"
IOCG = "Iron oxide copper-gold"


def build() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (deposits kept, per-cell labels, filter counts, all IOCG deposits incl. outside the grid)."""
    counts = []
    log = lambda step, n: counts.append({"step": step, "count": int(n)})  # noqa: E731

    d = pd.read_excel(XLSX, sheet_name="Australia")
    d = d.loc[:, ~d.columns.duplicated()].copy()
    log("1. all deposits in Appendix A", len(d))

    d = d.dropna(subset=["Longitude", "Latitude"])
    d = d[d.Longitude.between(-180, 180) & d.Latitude.between(-90, 90)]
    log("2. valid coordinates", len(d))

    group = d["Principal deposit group"].astype(str).str.strip()
    principal = group.eq(IOCG)
    log("3. principal group = IOCG", principal.sum())

    later_groups = [c for c in d.columns if str(c).startswith("Deposit group")]
    related = ~principal & d[later_groups].astype(str).apply(lambda s: s.str.strip().eq(IOCG)).any(axis=1)
    d = d[principal | related].copy()
    d["label_source"] = np.where(principal[d.index], "principal", "related")
    log("4. + IOCG in a later deposit group", len(d))

    # Every IOCG deposit, even outside the grid: the API keeps targets away from all of them.
    all_known = d[["Deposit", "Longitude", "Latitude"]].set_axis(["name", "lon", "lat"], axis=1)

    g = gridmod.load()
    x, y = Transformer.from_crs(gridmod.GEO, gridmod.CRS, always_xy=True).transform(d.Longitude.values, d.Latitude.values)
    d["row"], d["col"] = gridmod.locate(g.attrs["x0"], g.attrs["y0"], x, y, g.attrs["cell_m"])
    d = d.merge(g[["cell_id", "row", "col"]], on=["row", "col"], how="inner")
    log("5. inside the grid (GA data footprint)", len(d))

    keep = ["Deposit", "Principal deposit type", "label_source", "Longitude", "Latitude", "Subprovince", "cell_id"]
    deposits = d[keep].rename(columns={"Deposit": "name", "Principal deposit type": "deposit_type",
                                       "Longitude": "lon", "Latitude": "lat", "Subprovince": "subprovince"})

    per_cell = deposits.groupby("cell_id").agg(deposit_names=("name", " | ".join), n_deposits=("name", "size"))
    log("6. unique positive cells", len(per_cell))

    labels = g[["cell_id"]].merge(per_cell, on="cell_id", how="left")
    labels["label"] = labels.n_deposits.notna().astype("int8")
    labels["n_deposits"] = labels.n_deposits.fillna(0).astype("int16")
    return deposits, labels, pd.DataFrame(counts), all_known


if __name__ == "__main__":
    deposits, labels, counts, all_known = build()
    (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
    all_known.to_parquet(ROOT / "data/interim/deposits_iocg_all.parquet", index=False)
    deposits.to_parquet(ROOT / "data/interim/deposits_iocg.parquet", index=False)
    labels.to_parquet(ROOT / "data/processed/labels.parquet", index=False)
    counts.to_csv(ROOT / "reports/label_counts.csv", index=False)
    print(counts.to_string(index=False))
    print(f"\npositives {labels.label.sum()} of {len(labels):,} cells ({labels.label.mean():.4%})")
