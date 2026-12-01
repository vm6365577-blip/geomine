"""Part 2: per-cell feature table from GA's proxy rasters.

Each 90 m proxy raster is reprojected onto the 2 km Albers grid with area
averaging and divided by 1000, so a binary proxy becomes "share of the cell
inside the zone" and a continuous proxy becomes its cell mean (both 0-1).

GA's potential maps are resampled the same way into a separate file; they are
a comparison baseline only and never enter features.parquet (leakage rule 1).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from . import grid as gridmod

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed"


def _slug(text: str, n: int = 32) -> str:
    text = re.sub(r"^[A-Z]\d\w*[:\s]+", "", str(text))  # drop a leading code like "P1: " or "D1c "
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:n].rstrip("_")


def _resample(path: Path, g: pd.DataFrame, scale: float) -> np.ndarray:
    """Area-average a raster onto the grid; returns one value per grid row (NaN where no data)."""
    x0, y0, cell = g.attrs["x0"], g.attrs["y0"], g.attrs["cell_m"]
    nrow, ncol = int(g.row.max()) + 1, int(g.col.max()) + 1
    # Our row 0 is the southernmost; rasters store north first, so flip at the end.
    dst_transform = from_origin(x0, y0 + nrow * cell, cell, cell)
    dst = np.full((nrow, ncol), np.nan, dtype="float32")
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, 1), dst, dst_transform=dst_transform, dst_crs=gridmod.CRS,
                  dst_nodata=np.nan, resampling=Resampling.average)
    dst = dst[::-1]
    return dst[g.row.values, g.col.values] / scale


def layer_table() -> pd.DataFrame:
    inv = pd.read_csv(ROOT / "reports/inventory.csv")
    feat = inv[inv.role == "feature"].copy()
    feat["column"] = feat.component + "__" + feat.code.str.upper() + "_" + feat.description.map(_slug)
    # GA's Coverage model uses only consistently mapped (geophysical) layers; the rest come from
    # mapped surface geology, which is blank under younger cover for lack of mapping, not of rocks.
    feat["geophysics"] = feat.in_coverage.astype(bool)
    return feat


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    g = gridmod.load()
    layers = layer_table()

    f = pd.DataFrame({"cell_id": g.cell_id.values})
    for _, L in layers.iterrows():
        f[L.column] = _resample(ROOT / L.file, g, scale=1000.0)
        print(f"  {L.column}")

    cols = list(layers.column)
    f["valid_frac"] = f[cols].notna().mean(axis=1).astype("float32")
    geo_cols = list(layers.loc[~layers.geophysics, "column"])
    f["n_geology_proxies_on"] = (f[geo_cols] > 0).sum(axis=1).astype("int16")
    f["n_geophysics_proxies_on"] = (f[list(layers.loc[layers.geophysics, "column"])] > 0).sum(axis=1).astype("int16")
    f[cols] = f[cols].fillna(0.0)  # only edge cells; valid_frac records it

    inv = pd.read_csv(ROOT / "reports/inventory.csv")
    ga = pd.DataFrame({"cell_id": g.cell_id.values})
    for _, L in inv[inv.role == "ga_baseline"].iterrows():
        ga[f"ga_{L.assessment}_{L.component}"] = _resample(ROOT / L.file, g, scale=1.0)
    return f, ga


def validate(f: pd.DataFrame, ga: pd.DataFrame, n_cells: int) -> None:
    """Fail loudly instead of writing a broken table."""
    feat = [c for c in f.columns if "__" in c]
    problems = []
    if len(f) != n_cells or len(ga) != n_cells:
        problems.append(f"row count {len(f)}/{len(ga)} != grid {n_cells}")
    if not f.cell_id.is_unique:
        problems.append("duplicate cell_id")
    if f[feat].isna().any().any():
        problems.append("NaN in features")
    lo, hi = f[feat].min().min(), f[feat].max().max()
    if lo < 0 or hi > 1 + 1e-6:
        problems.append(f"feature range {lo}..{hi} outside 0..1")
    if any(c.lower().startswith(("iocg", "ga_")) for c in f.columns):
        problems.append("GA potential map found in features (leakage rule 1)")
    if {c.split("__")[0] for c in feat} != {"source", "energy", "pathway", "deposition"}:
        problems.append("a mineral-system component has no features")
    if problems:
        raise ValueError("feature validation failed: " + "; ".join(problems))


if __name__ == "__main__":
    f, ga = build()
    validate(f, ga, len(gridmod.load()))
    f.to_parquet(OUT / "features.parquet", index=False)
    ga.to_parquet(OUT / "ga_maps.parquet", index=False)
    layer_table()[["code", "component", "column", "description", "geophysics", "ga_weight", "in_coverage"]] \
        .to_csv(ROOT / "reports/feature_dictionary.csv", index=False)
    print(f"features {f.shape}, ga_maps {ga.shape}; validation passed")
