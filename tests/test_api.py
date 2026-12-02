"""Part 5 checks: every endpoint answers, bad input is rejected cleanly, targets obey their rules."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data/processed/models/gboost_mono.joblib").exists(),
                                reason="run `make all` first")
CLONCURRY = {"lat": -20.70, "lon": 140.50}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from src.geomine.api import app
    with TestClient(app) as c:  # `with` runs the startup loading
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["n_cells"] == 191_721


def test_meta_reports_spatial_validation_only(client):
    m = client.get("/meta").json()
    assert m["validation"]["results"] and all(r["cv"].startswith("spatial") for r in m["validation"]["results"])
    assert "CC BY 4.0" in m["attribution"]


def test_every_json_route_has_a_typed_response(client):
    spec = client.get("/openapi.json").json()
    untyped = [p for p, ops in spec["paths"].items() for op in ops.values()
               if (sch := op["responses"]["200"].get("content", {}).get("application/json", {}).get("schema")) is not None
               and not (sch.get("$ref") or sch.get("items"))]
    assert untyped == ["/layers/deposits.geojson"]  # GeoJSON keeps its standard shape; everything else is typed


def test_cell_at_cloncurry(client):
    c = client.get("/cell", params=CLONCURRY).json()
    assert abs(c["lat"] + 20.70) < 0.02 and abs(c["lon"] - 140.50) < 0.02
    assert 0 <= c["percentile"] <= 100 and set(c["components"]) == {"source", "energy", "pathway", "deposition"}


def test_explain_adds_up(client):
    e = client.get("/explain", params=CLONCURRY).json()
    assert sum(e["contributions"].values()) == pytest.approx(e["score"] - e["reference_score"], abs=0.05)


def test_targets_are_spaced_and_away_from_known(client):
    from pyproj import Geod
    t = client.get("/targets", params={"n": 8, "min_spacing_km": 25, "min_km_from_known": 15}).json()
    assert [x["rank"] for x in t] == list(range(1, 9))
    assert all(x["km_to_nearest_known"] >= 15 and x["reason"] for x in t)
    scores = [x["score"] for x in t]
    assert scores == sorted(scores, reverse=True)
    geod = Geod(ellps="GRS80")
    for i, a in enumerate(t):
        for b in t[i + 1:]:
            km = geod.inv(a["lon"], a["lat"], b["lon"], b["lat"])[2] / 1000
            assert km > 24  # 25 km in Albers metres, small slack for rounding and projection


@pytest.mark.parametrize("path,params,code", [
    ("/cell", {"lat": 500, "lon": 140}, 422),
    ("/cell", {"lat": "hello", "lon": 140}, 422),
    ("/cell", {"lat": -33.87, "lon": 151.21}, 404),  # Sydney
    ("/explain", {"lat": -20.7}, 422),                # missing lon
    ("/targets", {"n": 10_000}, 422),
    ("/layers/nope.png", {}, 404),
])
def test_bad_input_is_rejected_not_crashed(client, path, params, code):
    assert client.get(path, params=params).status_code == code


def test_layers_are_pngs_with_bounds(client):
    ls = client.get("/layers").json()
    assert {"score", "uncertainty", "source"} <= {l["name"] for l in ls}
    (s, w), (n, e) = ls[0]["bounds"]
    assert -23 < s < n < -13 and 132 < w < e < 143
    r = client.get(ls[0]["url"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"


def test_ask_without_analyst_degrades_gracefully(client, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    r = client.post("/ask", json={"question": "Where should we drill?"})
    assert r.status_code == 200 and r.json()["available"] is False
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_targets_avoid_known_deposits_outside_the_grid(client):
    # Osborne sits ~46 km outside the grid; it must still count as a known deposit.
    assert "Osborne" in set(client.app.state.s.dep_names)


def test_ui_page_is_served_with_attribution(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "Contains data from Geoscience Australia, licensed under CC BY 4.0." in r.text


def test_deposits_geojson_is_lon_lat(client):
    gj = client.get("/layers/deposits.geojson").json()
    assert len(gj["features"]) == 47
    eh = next(f for f in gj["features"] if f["properties"]["name"].startswith("Ernest Henry"))
    lon, lat = eh["geometry"]["coordinates"]
    assert abs(lon - 140.7) < 0.2 and abs(lat + 20.4) < 0.2  # GeoJSON order is [lon, lat]


def test_targets_bbox_filters_and_validates(client):
    box = (139.5, -21.5, 141.0, -19.5)
    t = client.get("/targets", params={"n": 5, "bbox": ",".join(map(str, box))}).json()
    assert t and all(box[0] <= x["lon"] <= box[2] and box[1] <= x["lat"] <= box[3] for x in t)
    for bad in ["1,2,3", "a,b,c,d", "141,-21,139,-19"]:
        assert client.get("/targets", params={"bbox": bad}).status_code == 422


def test_ga_layer_is_whole_region_percentile(client):
    assert "ga_comprehensive" in {l["name"] for l in client.get("/layers").json()}
    r = client.get("/layers/ga_comprehensive.png")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"


def test_compare_with_ga_uses_percentiles(client):
    c = client.get("/compare", params=CLONCURRY).json()
    assert 0 <= c["ga_percentile"] <= 100 and set(c["components"]) == {"source", "energy", "pathway", "deposition"}
    assert all(0 <= v["ours"] <= 100 and 0 <= v["ga"] <= 100 for v in c["components"].values())


def test_area_summary_best_cell_is_inside(client):
    a = client.get("/area", params={"bbox": "139.0,-21.2,140.0,-20.2"}).json()
    assert a["n_cells"] > 100 and 139.0 <= a["best"]["lon"] <= 140.0 and -21.2 <= a["best"]["lat"] <= -20.2
    assert a["best"]["percentile"] >= a["mean_percentile"]
    assert client.get("/area", params={"bbox": "150,-40,151,-39"}).status_code == 404
