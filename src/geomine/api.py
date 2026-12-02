"""Part 5: HTTP API over the scores, explanations and validation results.

Everything is loaded into memory once at startup; requests are lookups plus, for
/explain and /targets, a few dozen model calls. Run with `make serve`, docs at /docs.
"""
import io
import json
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy.spatial import cKDTree

from . import grid as gridmod
from .explain import MODEL, MODEL_VERSION, ROOT, Explainer
from .models import COMPONENTS

ATTRIBUTION = "Contains data from Geoscience Australia, licensed under CC BY 4.0."
STATIC = Path(__file__).parent / "static"
WEB = "EPSG:3857"  # layers are rendered in web-map projection so they overlay exactly


# ---------- schemas ----------
class Health(BaseModel):
    status: str
    model_version: str
    n_cells: int


class Baseline(BaseModel):
    score: float
    percentile: float


class Cell(BaseModel):
    cell_id: str
    lat: float
    lon: float
    score: float = Field(description="Main model score, 0-100")
    percentile: float = Field(description="Rank of this cell among all cells, 0-100")
    percentile_spread: float = Field(description="SD of the percentile across the 5 fold models")
    components: dict[str, float] = Field(description="Baseline component strengths, 0-1")
    baseline: Baseline
    model_version: str


class Driver(BaseModel):
    layer: str
    component: str
    text: str
    score_drop_if_absent: float


class Coverage(BaseModel):
    missing_layers: list[str]
    geology_proxies_on: int
    geophysics_proxies_on: int
    percentile_spread: float
    confidence: str


class Explanation(BaseModel):
    cell_id: str
    lat: float
    lon: float
    score: float
    percentile: float
    reference_score: float = Field(description="Score of a cell with no favourable proxies")
    contributions: dict[str, float] = Field(description="Shapley points per component; sum = score - reference_score")
    components: dict[str, float]
    top_drivers: list[str]
    driver_detail: list[Driver]
    limiting_factors: list[str]
    coverage: Coverage
    baseline: Baseline
    model_version: str


class Target(BaseModel):
    rank: int
    cell_id: str
    lat: float
    lon: float
    score: float
    percentile: float
    km_to_nearest_known: float
    nearest_known: str
    confidence: str
    reason: str


class Layer(BaseModel):
    name: str
    url: str
    description: str
    bounds: list[list[float]] = Field(description="[[south, west], [north, east]] in degrees")
    colormap: str
    value_range: list[float]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class AskResponse(BaseModel):
    available: bool
    answer: str | None
    message: str


# ---------- state loaded once ----------
class State:
    def __init__(self):
        self.ex = ex = Explainer()
        g, s = ex.grid, ex.scores
        self.validation = json.loads((ROOT / "reports/validation.json").read_text())
        # GA's final map, ranked over the whole region; for display and comparison only, never a model input.
        ga = pd.read_parquet(ROOT / "data/processed/ga_maps.parquet")
        assert (ga.cell_id.values == g.cell_id.values).all()
        s["ga_comprehensive_pct"] = (100 * ga.ga_comprehensive_final.rank(pct=True)).astype("float32").to_numpy()
        dep = pd.read_parquet(ROOT / "data/interim/deposits_iocg_all.parquet")
        in_grid = set(pd.read_parquet(ROOT / "data/interim/deposits_iocg.parquet").name)
        self.deposits = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(d.lon), float(d.lat)]},
             "properties": {"name": d.name, "in_grid": d.name in in_grid}} for d in dep.itertuples()]}
        to_albers = Transformer.from_crs(gridmod.GEO, gridmod.CRS, always_xy=True)
        dx, dy = to_albers.transform(dep.lon.values, dep.lat.values)
        self.dep_names = dep.name.to_numpy()
        dist, idx = cKDTree(np.c_[dx, dy]).query(np.c_[g.x, g.y])
        self.km_known, self.nearest_known = dist / 1000, idx
        self.xy = np.c_[g.x, g.y]
        # Best first; ties broken by cell order so results are repeatable.
        self.order = np.lexsort((np.arange(len(s)), -s[f"{MODEL}_score"].to_numpy()))

    def lookup(self, lat: float, lon: float) -> int:
        i = self.ex.cell_index(lat, lon)
        if i is None:
            raise HTTPException(404, f"point ({lat}, {lon}) is outside the study area")
        return i


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.s = State()
    yield


app = FastAPI(title="GeoMine IOCG prospectivity API", version=MODEL_VERSION, lifespan=lifespan,
              description=f"IOCG prospectivity for the Tennant Creek - Mt Isa region on a 2 km grid. {ATTRIBUTION}")

Lat = Query(ge=-90, le=90, description="Latitude, decimal degrees (GDA94)")
Lon = Query(ge=-180, le=180, description="Longitude, decimal degrees (GDA94)")


def st(request: Request) -> State:
    return request.app.state.s


# ---------- endpoints ----------
@app.get("/health", response_model=Health)
def health(request: Request):
    return Health(status="ok", model_version=MODEL_VERSION, n_cells=len(st(request).ex.grid))


@app.get("/meta")
def meta(request: Request):
    s = st(request)
    g = s.ex.grid
    spatial = [r for r in s.validation["results"] if r["cv"].startswith("spatial")]
    return {
        "model_version": MODEL_VERSION,
        "main_model": MODEL,
        "grid": {"crs_analysis": gridmod.CRS, "crs_input": gridmod.GEO, "cell_km": g.attrs["cell_m"] / 1000,
                 "n_cells": len(g),
                 "bounds": {"west": float(g.lon.min()), "south": float(g.lat.min()),
                            "east": float(g.lon.max()), "north": float(g.lat.max())}},
        "components": list(COMPONENTS),
        "features": s.ex.columns,
        "labels": {"positive_cells": s.validation["n_positive_cells"], "known_iocg_deposits_incl_outside_grid": len(s.dep_names)},
        "validation": {"scheme": f"spatial block CV, {s.validation['block_km']:.0f} km blocks, "
                                 f"{s.validation['n_folds']} folds", "results": spatial},
        "sources": [
            "Geoscience Australia, Tennant Creek - Mt Isa IOCG mineral potential assessment (eCat 130587)",
            "Geoscience Australia, Australian mineral deposits database (eCat 149917)",
        ],
        "attribution": ATTRIBUTION,
    }


@app.get("/cell", response_model=Cell)
def cell(request: Request, lat: float = Lat, lon: float = Lon):
    s = st(request)
    i = s.lookup(lat, lon)
    r, g = s.ex.scores.iloc[i], s.ex.grid.iloc[i]
    return Cell(cell_id=g.cell_id, lat=round(float(g.lat), 4), lon=round(float(g.lon), 4),
                score=round(float(r[f"{MODEL}_score"]), 2), percentile=round(float(r[f"{MODEL}_pct"]), 1),
                percentile_spread=round(float(r[f"{MODEL}_pct_sd"]), 1),
                components={k: round(float(r[f"comp_{k}"]), 3) for k in COMPONENTS},
                baseline=Baseline(score=round(float(r.baseline_score), 2), percentile=round(float(r.baseline_pct), 1)),
                model_version=MODEL_VERSION)


@app.get("/explain", response_model=Explanation)
def explain(request: Request, lat: float = Lat, lon: float = Lon):
    s = st(request)
    return s.ex.explain(s.lookup(lat, lon))


@app.get("/targets", response_model=list[Target])
def targets(request: Request,
            n: int = Query(10, ge=1, le=50, description="How many targets"),
            min_spacing_km: float = Query(20, ge=0, le=500, description="Minimum distance between targets"),
            min_km_from_known: float = Query(10, ge=0, le=500,
                                             description="Exclude ground this close to a known IOCG deposit"),
            bbox: str | None = Query(None, description="Only cells inside west,south,east,north (degrees)",
                                     examples=["139.5,-21.5,141,-19.5"])):
    """Greedy pick: best remaining cell that is far enough from known deposits and from targets
    already picked. Known deposits are only an output filter here, never a model input."""
    s = st(request)
    ok = s.km_known >= min_km_from_known
    if bbox is not None:
        try:
            west, south, east, north = (float(v) for v in bbox.split(","))
        except ValueError:
            raise HTTPException(422, "bbox must be four numbers: west,south,east,north")
        if not (west < east and south < north):
            raise HTTPException(422, "bbox needs west < east and south < north")
        g = s.ex.grid
        ok &= g.lon.between(west, east).to_numpy() & g.lat.between(south, north).to_numpy()
    picked: list[int] = []
    for i in s.order[ok[s.order]]:
        if picked and np.hypot(*(s.xy[picked] - s.xy[i]).T).min() < min_spacing_km * 1000:
            continue
        picked.append(i)
        if len(picked) == n:
            break
    out = []
    for rank, i in enumerate(picked, 1):
        r, g = s.ex.scores.iloc[i], s.ex.grid.iloc[i]
        drivers = s.ex.drivers(i, top=1)
        reason = f"Main driver: {drivers[0]['text']}" if drivers else "No single proxy dominates the score"
        out.append(Target(rank=rank, cell_id=g.cell_id, lat=round(float(g.lat), 4), lon=round(float(g.lon), 4),
                          score=round(float(r[f"{MODEL}_score"]), 2), percentile=round(float(r[f"{MODEL}_pct"]), 1),
                          km_to_nearest_known=round(float(s.km_known[i]), 1),
                          nearest_known=str(s.dep_names[s.nearest_known[i]]),
                          confidence=s.ex.coverage(i)["confidence"], reason=reason))
    return out


# ---------- map layers ----------
LAYERS = {
    "score": (f"{MODEL}_pct", "Main model percentile (0-100)", "viridis", (0, 100)),
    "uncertainty": (f"{MODEL}_pct_sd", "Spread of percentile across fold models", "magma", (0, 30)),
    "baseline": ("baseline_pct", "Knowledge-driven baseline percentile", "viridis", (0, 100)),
    **{k: (f"comp_{k}", f"Baseline {k} component strength (0-1)", "cividis", (0, 1)) for k in COMPONENTS},
    "ga_comprehensive": ("ga_comprehensive_pct", "Geoscience Australia's comprehensive map, percentile (comparison only)",
                         "viridis", (0, 100)),
}


@lru_cache(maxsize=None)
def render(ex: Explainer, name: str) -> tuple[bytes, list[list[float]]]:
    """Grid values -> PNG in web-map projection, transparent outside the study area."""
    col, _, cmap, (lo, hi) = LAYERS[name]
    g, cell = ex.grid, ex.grid.attrs["cell_m"]
    nrow, ncol = int(g.row.max()) + 1, int(g.col.max()) + 1
    src = np.full((nrow, ncol), np.nan, "float32")
    src[g.row.to_numpy(), g.col.to_numpy()] = ex.scores[col].to_numpy()
    src = src[::-1]  # row 0 is the southernmost
    src_tf = from_origin(g.attrs["x0"], g.attrs["y0"] + nrow * cell, cell, cell)
    left, bottom, right, top = g.attrs["x0"], g.attrs["y0"], g.attrs["x0"] + ncol * cell, g.attrs["y0"] + nrow * cell
    dst_tf, w, h = calculate_default_transform(gridmod.CRS, WEB, ncol, nrow, left, bottom, right, top)
    dst = np.full((h, w), np.nan, "float32")
    reproject(src, dst, src_transform=src_tf, src_crs=gridmod.CRS, dst_transform=dst_tf, dst_crs=WEB,
              resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    rgba = matplotlib.colormaps[cmap](np.clip((dst - lo) / (hi - lo), 0, 1))
    rgba[np.isnan(dst), 3] = 0
    buf = io.BytesIO()
    Image.fromarray((rgba * 255).astype("uint8"), "RGBA").save(buf, "PNG", optimize=True)
    to_geo = Transformer.from_crs(WEB, "EPSG:4326", always_xy=True)
    west, north = to_geo.transform(dst_tf.c, dst_tf.f)
    east, south = to_geo.transform(dst_tf.c + w * dst_tf.a, dst_tf.f + h * dst_tf.e)
    return buf.getvalue(), [[south, west], [north, east]]


@app.get("/layers", response_model=list[Layer])
def layers(request: Request):
    ex = st(request).ex
    return [Layer(name=k, url=f"/layers/{k}.png", description=d, bounds=render(ex, k)[1], colormap=c, value_range=list(v))
            for k, (_, d, c, v) in LAYERS.items()]


@app.get("/layers/{name}.png", response_class=Response,
         responses={200: {"content": {"image/png": {}}}, 404: {"description": "Unknown layer"}})
def layer_png(name: str, request: Request):
    if name not in LAYERS:
        raise HTTPException(404, f"unknown layer '{name}'; choose from {sorted(LAYERS)}")
    return Response(render(st(request).ex, name)[0], media_type="image/png")


@app.get("/layers/deposits.geojson")
def deposits(request: Request):
    """Known IOCG deposits as GeoJSON points ([lon, lat]); in_grid=False lies outside the study grid."""
    return st(request).deposits


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


# ---------- AI analyst (filled in later) ----------
@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest):
    # shortcut: placeholder until the grounded analyst exists; the rest of the API works without it.
    return AskResponse(available=False, answer=None,
                       message="The AI analyst is not configured yet. Use /cell, /explain and /targets directly.")
