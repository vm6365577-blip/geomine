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


def test_ask_without_analyst_degrades_gracefully(client):
    r = client.post("/ask", json={"question": "Where should we drill?"})
    assert r.status_code == 200 and r.json()["available"] is False
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_targets_avoid_known_deposits_outside_the_grid(client):
    # Osborne sits ~46 km outside the grid; it must still count as a known deposit.
    assert "Osborne" in set(client.app.state.s.dep_names)
