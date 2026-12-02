"""Part 4: per-cell explanations for the main model (monotone gradient boosting).

Component contributions are exact Shapley values over the four mineral-system
components. "Absent" means the component's proxies set to 0 (ingredient not present),
so contributions add up exactly to score - reference_score, where reference_score is
the model's score for a cell with no favourable proxies at all. With a monotone model
and a zero reference, every contribution is >= 0.

Top drivers: the proxies whose removal (set to 0) drops this cell's score most.
"""
from functools import cached_property
from itertools import combinations
from math import factorial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyproj import Transformer

from . import grid as gridmod
from .models import COMPONENTS, component_of

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed"
MODEL = "gboost_mono"
MODEL_VERSION = "gboost_mono-v1"
UNCERTAIN_SD = 15.0  # percentile points of spread across fold models

# Plain words a geologist recognises, keyed by GA criterion code.
PLAIN = {
    "D1A": "High-temperature felsic intrusions within 10 km",
    "D1B": "High-temperature felsic intrusions within 30 km",
    "D1C": "Other I-type granites within 10 km",
    "D2A": "Abundant mafic-ultramafic igneous rocks within 10 km",
    "D2B": "Minor mafic-ultramafic igneous rocks within 10 km",
    "D2C": "Abundant mafic-ultramafic igneous rocks within 30 km",
    "D2D": "Minor mafic-ultramafic igneous rocks within 30 km",
    "D3": "Mafic intrusions or underplating in the deep crust",
    "P1": "Within 2.5 km of a mapped fault",
    "P2A": "Hanging wall of a crustal-scale domain boundary (within 75 km)",
    "P2B": "Footwall of a crustal-scale domain boundary (within 10 km)",
    "P3": "Lithospheric block boundary zone",
    "P4": "Conductive crustal zone marking a fluid pathway",
    "S1B": "Evaporite-bearing rocks (brine source)",
    "S2": "I- and A-type felsic igneous rocks within 5 km",
    "S3A": "Abundant mafic-ultramafic igneous rocks within 5 km",
    "S3B": "Minor mafic-ultramafic igneous rocks within 5 km",
    "S4": "Iron-oxide-rich rocks or ironstones mapped",
    "S5": "Sodic-calcic regional alteration",
    "S6": "Metasomatised (fertile) lithospheric mantle below",
    "T1B1": "Strongly magnetic, dense magnetite-rich rocks",
    "T1B2": "Magnetic, dense magnetite-rich rocks",
    "T1B3": "Moderately magnetic, dense magnetite-rich rocks",
    "T1B4": "Weakly magnetic, dense magnetite-rich rocks",
    "T1C1": "Dense, weakly magnetic hematite-rich rocks",
    "T1C2": "Dense, weakly magnetic hematite-rich rocks (moderate density)",
    "T1C3": "Weakly magnetic hematite-rich rocks (lower density)",
    "T1C4": "Weakly magnetic hematite-rich rocks (lowest density)",
    "T2": "Where hematite meets magnetite (redox boundary)",
    "T3": "Potassic alteration",
}
CONTINUOUS = {"D3", "P3", "P4", "S6"}  # graded models, not "share of cell inside a zone"


def code_of(col: str) -> str:
    return col.split("__")[1].split("_")[0]


def describe(col: str, value: float) -> str:
    code = code_of(col)
    amount = f"strength {value:.2f}" if code in CONTINUOUS else f"{value:.0%} of cell"
    return f"{PLAIN.get(code, code)} ({component_of(col)}, {amount})"


class Explainer:
    def __init__(self):
        bundle = joblib.load(PROC / "models" / f"{MODEL}.joblib")
        self.model, self.columns = bundle["model"], bundle["columns"]
        self.features = pd.read_parquet(PROC / "features.parquet")
        self.scores = pd.read_parquet(PROC / "scores.parquet")
        self.grid = gridmod.load()
        self.X = self.features[self.columns].to_numpy("float32")
        self.groups = {k: np.array([component_of(c) == k for c in self.columns]) for k in COMPONENTS}
        self.reference_score = float(self.predict(np.zeros((1, len(self.columns)), "float32"))[0])
        self._rc = {(r, c): i for i, (r, c) in enumerate(zip(self.grid.row, self.grid.col))}
        self._to_albers = Transformer.from_crs(gridmod.GEO, gridmod.CRS, always_xy=True)

    def predict(self, X) -> np.ndarray:
        return 100 * self.model.predict_proba(X)[:, 1]

    # ---- lookup ----
    def cell_index(self, lat: float, lon: float) -> int | None:
        x, y = self._to_albers.transform(lon, lat)
        r, c = gridmod.locate(self.grid.attrs["x0"], self.grid.attrs["y0"], x, y, self.grid.attrs["cell_m"])
        return self._rc.get((int(r), int(c)))

    # ---- exact component Shapley ----
    def component_shapley(self, X: np.ndarray) -> np.ndarray:
        """(n, 4) contributions in score points; rows sum to predict(X) - reference_score."""
        n = len(COMPONENTS)
        value = {}
        for size in range(n + 1):
            for S in combinations(range(n), size):
                keep = np.zeros(X.shape[1], bool)
                for k in S:
                    keep |= self.groups[COMPONENTS[k]]
                value[S] = self.predict(np.where(keep, X, 0).astype("float32"))
        phi = np.zeros((len(X), n))
        for k in range(n):
            others = [j for j in range(n) if j != k]
            for size in range(n):
                w = factorial(size) * factorial(n - size - 1) / factorial(n)
                for S in combinations(others, size):
                    phi[:, k] += w * (value[tuple(sorted(S + (k,)))] - value[S])
        return phi

    # ---- drivers ----
    def drivers(self, i: int, top: int = 3) -> list[dict]:
        x = self.X[i]
        on = np.where(x > 0)[0]
        if len(on) == 0:
            return []
        trials = np.repeat(x[None, :], len(on), axis=0)
        trials[np.arange(len(on)), on] = 0
        drop = self.predict(x[None, :])[0] - self.predict(trials)
        order = np.argsort(-drop)[:top]
        return [{"layer": self.columns[on[j]], "component": component_of(self.columns[on[j]]),
                 "text": describe(self.columns[on[j]], float(x[on[j]])), "score_falls_by_if_absent": round(float(drop[j]), 2)}
                for j in order if drop[j] > 0]

    def coverage(self, i: int) -> dict:
        geology_on = int(self.features.n_geology_proxies_on.iat[i])
        sd = float(self.scores[f"{MODEL}_pct_sd"].iat[i])
        thin = ["mapped surface geology (nothing mapped here; ground may be under cover)"] if geology_on == 0 else []
        if sd > UNCERTAIN_SD:
            thin.append(f"fold models disagree (percentile spread {sd:.1f})")
        return {"missing_layers": thin, "geology_proxies_on": geology_on,
                "geophysics_proxies_on": int(self.features.n_geophysics_proxies_on.iat[i]),
                "percentile_spread": round(sd, 1), "confidence": ["high", "medium", "low"][len(thin)]}

    # ---- full explanation ----
    def explain(self, i: int) -> dict:
        s = self.scores.iloc[i]
        g = self.grid.iloc[i]
        phi = self.component_shapley(self.X[i:i + 1])[0]
        score = float(self.predict(self.X[i:i + 1])[0])
        comp_vals = {k: round(float(s[f"comp_{k}"]), 3) for k in COMPONENTS}
        limiting = [f"No {k} proxies present in this cell" for k in COMPONENTS if s[f"comp_{k}"] == 0]
        drivers = self.drivers(i)
        return {
            "cell_id": g.cell_id, "lat": round(float(g.lat), 4), "lon": round(float(g.lon), 4),
            "score": round(score, 2), "percentile": round(float(s[f"{MODEL}_pct"]), 1),
            "reference_score": round(self.reference_score, 2),
            "contributions": {k: round(float(v), 2) for k, v in zip(COMPONENTS, phi)},
            "components": comp_vals,
            "top_drivers": [d["text"] for d in drivers],
            "driver_detail": drivers,
            "limiting_factors": limiting,
            "coverage": self.coverage(i),
            "baseline": {"score": round(float(s.baseline_score), 2), "percentile": round(float(s.baseline_pct), 1)},
            "model_version": MODEL_VERSION,
        }

    @cached_property
    def all_contributions(self) -> pd.DataFrame:
        phi = self.component_shapley(self.X)
        out = pd.DataFrame(phi, columns=[f"contrib_{k}" for k in COMPONENTS]).astype("float32")
        out.insert(0, "cell_id", self.grid.cell_id.values)
        return out


if __name__ == "__main__":
    import json
    ex = Explainer()
    contrib = ex.all_contributions
    contrib.to_parquet(PROC / "explanations.parquet", index=False)
    gap = np.abs(contrib.filter(like="contrib_").sum(axis=1) - (ex.predict(ex.X) - ex.reference_score)).max()
    print(f"wrote explanations.parquet; reference score {ex.reference_score:.3f}; max additivity error {gap:.2e}")
    for name, lat, lon in [("Cloncurry", -20.70, 140.50), ("Tennant Creek", -19.65, 134.19)]:
        print(f"\n== {name}")
        print(json.dumps(ex.explain(ex.cell_index(lat, lon)), indent=1))
