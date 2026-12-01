"""Step 1.3 + 1.4: list every layer in the GA package and tag its role and component.

role:
  feature      GA input/proxy raster, allowed as a model feature
  ga_baseline  GA potential map, comparison only (leakage rule 1)
  boundary     study-area outline
"""
from pathlib import Path

import pandas as pd
import pyogrio
import rasterio

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PKG = RAW / "iocg_package" / "TISA_IOCG_Prospectivity"
TIFS = RAW / "tifs"

# GA's criterion-code prefixes -> mineral-system component
COMPONENT = {"S": "source", "D": "energy", "P": "pathway", "T": "deposition"}


def criteria_table() -> pd.DataFrame:
    """GA's description, final weight and model membership for each proxy code."""
    t = pd.read_excel(PKG / "IOCG Assessment Criteria Table.xlsx", header=None, skiprows=3)
    t = t[[3, 4, 5, 7, 15]]
    t.columns = ["code", "in_comprehensive", "in_coverage", "description", "ga_weight"]
    t = t.dropna(subset=["code"])
    t["code"] = t["code"].astype(str).str.strip().str.lower()
    t = t[~t["code"].str.startswith(("^", "*"))]  # GA marks layers absent from this region
    t["in_comprehensive"] = t["in_comprehensive"].astype(str).str.strip().eq("Y")
    t["in_coverage"] = t["in_coverage"].astype(str).str.strip().eq("Y")
    t["description"] = t["description"].astype(str).str.split("\n").str[0].str.strip()
    return t.set_index("code")


def raster_row(path: Path) -> dict:
    with rasterio.open(path) as ds:
        band = ds.read(1, masked=True)
        return {
            "layer": path.stem,
            "file": str(path.relative_to(ROOT)),
            "type": "raster",
            "crs": ds.crs.to_string() if ds.crs else None,
            "width": ds.width,
            "height": ds.height,
            "res_x": ds.res[0],
            "res_y": ds.res[1],
            "xmin": ds.bounds.left, "ymin": ds.bounds.bottom,
            "xmax": ds.bounds.right, "ymax": ds.bounds.top,
            "dtype": ds.dtypes[0],
            "nodata": ds.nodata,
            "valid_frac": round(float(band.count() / band.size), 4),
            "min": float(band.min()) if band.count() else None,
            "max": float(band.max()) if band.count() else None,
            "n_unique": int(len(pd.unique(band.compressed()))),
        }


def build() -> pd.DataFrame:
    crit = criteria_table()
    rows = []

    for p in sorted((TIFS / "IOCG_Input_Data").glob("*.tif")):
        r = raster_row(p)
        code = p.stem.replace("_norm_int", "").lower()
        if code == "blank_raster":
            r.update(role="template", component=None)
        else:
            r.update(role="feature", component=COMPONENT[code[0].upper()], code=code)
            if code in crit.index:
                r.update(crit.loc[code].to_dict())
        rows.append(r)

    for p in sorted((TIFS / "IOCG_Prospectivity").glob("*.tif")):
        r = raster_row(p)
        parts = p.stem.split("_")  # IOCG_C_S_norm -> assessment C, component S
        r.update(
            role="ga_baseline",
            assessment={"C": "coverage", "Final": "comprehensive"}.get(parts[1], parts[1]),
            component=COMPONENT.get(parts[2]) if len(parts) > 2 else "final",
        )
        rows.append(r)

    for p in sorted(TIFS.rglob("*.shp")):
        info = pyogrio.read_info(p)
        b = info["total_bounds"]
        rows.append({
            "layer": p.stem, "file": str(p.relative_to(ROOT)), "type": "vector",
            "geometry": info["geometry_type"], "n_features": info["features"],
            "fields": ",".join(info["fields"]), "crs": info["crs"],
            "xmin": b[0], "ymin": b[1], "xmax": b[2], "ymax": b[3], "role": "boundary",
        })

    # Record whether the geodatabases themselves open (the brief asks us to log failures).
    for gdb in sorted(PKG.glob("*.gdb")):
        status = []
        try:
            status.append(f"{len(pyogrio.list_layers(gdb))} vector layers")
        except Exception as e:
            status.append(f"vector: {type(e).__name__}")
        try:
            with rasterio.open(gdb) as ds:
                status.append(f"{len(ds.subdatasets)} raster subdatasets")
        except Exception as e:
            status.append(f"raster: {type(e).__name__}")
        rows.append({"layer": gdb.name, "file": str(gdb.relative_to(ROOT)), "type": "geodatabase",
                     "role": "not_used", "description": "; ".join(status) + " (same layers read from the GeoTIFF copies)"})

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build()
    out = ROOT / "reports" / "inventory.csv"
    df.to_csv(out, index=False)
    print(df.groupby(["role", "component"], dropna=False).size().to_string())
    print(f"\nwrote {len(df)} rows to {out.relative_to(ROOT)}")
