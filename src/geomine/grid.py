"""Step 1.5: build the analysis grid.

2 km square cells in GDA94 / Australian Albers (EPSG:3577, metres, equal-area).
A cell is kept when its centre falls on valid data in GA's Blank_raster, the
footprint shared by every GA layer. GA's investigation polygon is smaller and
would cut off Starra, SWAN, Mount Elliott and Kalman, so it is not used.

Why 2 km: GA's proxies are mostly 2.5-75 km buffers, so finer cells add rows
without adding information, and a deposit footprint fits inside one cell.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import rowcol
from rasterio.warp import transform_bounds

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "data/raw/tifs/IOCG_Input_Data/Blank_raster.tif"
CELL_M = 2000
CRS = "EPSG:3577"
GEO = "EPSG:4283"


def build(cell_m: int = CELL_M) -> pd.DataFrame:
    with rasterio.open(TEMPLATE) as ds:
        valid = ds.read_masks(1) > 0
        xmin, ymin, xmax, ymax = transform_bounds(ds.crs, CRS, *ds.bounds)
        # Snap the origin to a multiple of the cell size so cell edges are stable across runs.
        x0, y0 = np.floor(xmin / cell_m) * cell_m, np.floor(ymin / cell_m) * cell_m
        cols = np.arange(int(np.ceil((xmax - x0) / cell_m)))
        rows = np.arange(int(np.ceil((ymax - y0) / cell_m)))
        cc, rr = (a.ravel() for a in np.meshgrid(cols, rows))
        x, y = x0 + (cc + 0.5) * cell_m, y0 + (rr + 0.5) * cell_m  # cell centres

        lon, lat = Transformer.from_crs(CRS, GEO, always_xy=True).transform(x, y)
        prow, pcol = rowcol(ds.transform, lon, lat)  # template pixel under each centre
        prow, pcol = np.asarray(prow), np.asarray(pcol)
        on = (prow >= 0) & (prow < ds.height) & (pcol >= 0) & (pcol < ds.width)
        keep = np.zeros_like(on)
        keep[on] = valid[prow[on], pcol[on]]

    g = pd.DataFrame({"row": rr[keep], "col": cc[keep], "x": x[keep], "y": y[keep],
                      "lon": lon[keep], "lat": lat[keep]})
    g.insert(0, "cell_id", "c_" + g.row.astype(str) + "_" + g.col.astype(str))
    g.attrs = {"x0": x0, "y0": y0, "cell_m": cell_m}
    return g


def locate(x0: float, y0: float, x, y, cell_m: int = CELL_M):
    """Row/col of the cell containing Albers point(s) x, y."""
    return (np.floor((np.asarray(y) - y0) / cell_m).astype(int),
            np.floor((np.asarray(x) - x0) / cell_m).astype(int))


def load() -> pd.DataFrame:
    g = pd.read_parquet(ROOT / "data/interim/grid.parquet")
    x0, y0, cell_m = (ROOT / "data/interim/grid_origin.txt").read_text().split()
    g.attrs = {"x0": float(x0), "y0": float(y0), "cell_m": int(cell_m)}
    return g


if __name__ == "__main__":
    g = build()
    (ROOT / "data/interim").mkdir(parents=True, exist_ok=True)
    g.to_parquet(ROOT / "data/interim/grid.parquet", index=False)
    (ROOT / "data/interim/grid_origin.txt").write_text(f"{g.attrs['x0']} {g.attrs['y0']} {g.attrs['cell_m']}\n")
    print(f"{len(g):,} cells of {CELL_M / 1000:.0f} km = {len(g) * CELL_M**2 / 1e6:,.0f} km2")
    print(f"lon {g.lon.min():.2f}..{g.lon.max():.2f}  lat {g.lat.min():.2f}..{g.lat.max():.2f}")
