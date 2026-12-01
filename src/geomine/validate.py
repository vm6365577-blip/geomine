"""Part 3: spatial block cross-validation, metrics, final scores.

Blocks are 50 km x 50 km squares; StratifiedGroupKFold puts whole blocks into 5 folds
while spreading the few positives across folds. Every score is ranked within its own
test fold before pooling, so "top 10 % of area" means the top 10 % of that held-out ground.
Metrics treat unlabelled cells as negatives, so AUC and capture rates are lower bounds.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import grid as gridmod
from . import models as M

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed"
BLOCK_M = 50_000
N_FOLDS = 5
AREAS = (0.05, 0.10, 0.20)


# ---------- metrics ----------

def success_curve(score: np.ndarray, y: np.ndarray, seed: int = 0):
    """(area share, capture rate) from the highest score down. Ties are broken at random,
    which matches the expected capture of searching a tied band in random order."""
    tie = np.random.default_rng(seed).random(len(score))
    order = np.lexsort((tie, -np.asarray(score)))
    hits = np.cumsum(y[order])
    area = np.arange(1, len(y) + 1) / len(y)
    return area, hits / max(y.sum(), 1)


def capture_at(score, y, share: float) -> float:
    area, cap = success_curve(score, y)
    return float(cap[int(np.ceil(share * len(y))) - 1])


def metrics(score, y) -> dict:
    out = {"auc": float(roc_auc_score(y, score)), "n_pos": int(y.sum())}
    out.update({f"capture_{int(a * 100)}pct": capture_at(score, y, a) for a in AREAS})
    return out


def pct_rank(s) -> np.ndarray:
    return pd.Series(np.asarray(s)).rank(pct=True).to_numpy()


# ---------- cross-validation ----------

def folds(grid: pd.DataFrame, y: np.ndarray, spatial: bool = True):
    if spatial:
        blocks = (grid.x // BLOCK_M).astype(int).astype(str) + "_" + (grid.y // BLOCK_M).astype(int).astype(str)
        return list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=0).split(grid, y, blocks))
    return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=0).split(grid, y))


def cross_validate(y, scorers: dict, splits) -> tuple[pd.DataFrame, dict, dict]:
    """scorers: name -> fn(train_idx) returning scores for all cells.
    Returns per-fold metrics, pooled out-of-fold within-fold percentiles, and the
    per-fold full-region percentiles (for uncertainty)."""
    rows, oof, full = [], {}, {}
    for name, fn in scorers.items():
        oof[name] = np.full(len(y), np.nan)
        full[name] = []
        for k, (tr, te) in enumerate(splits):
            s = fn(tr)
            oof[name][te] = pct_rank(s[te])
            full[name].append(pct_rank(s))
            if y[te].sum() > 0:
                rows.append({"model": name, "fold": k, **metrics(s[te], y[te])})
    return pd.DataFrame(rows), oof, full


def training_rows(grid: pd.DataFrame, y: np.ndarray, tr: np.ndarray) -> np.ndarray:
    """Training rows of one fold. The near-deposit mask uses only this fold's training
    labels, so no test-block deposit can shape the training set (leakage rule 4)."""
    return tr[M.training_mask(grid.iloc[tr], y[tr])]


def ml_scorer(make, X, y, grid):
    def fit_predict(tr):
        tr = training_rows(grid, y, tr)
        return make().fit(X[tr], y[tr]).predict_proba(X)[:, 1]
    return fit_predict


def fixed_scorer(values):
    return lambda tr: np.asarray(values)


def run():
    g = gridmod.load()
    f = pd.read_parquet(PROC / "features.parquet")
    ga = pd.read_parquet(PROC / "ga_maps.parquet")
    y = pd.read_parquet(PROC / "labels.parquet").label.to_numpy()
    assert (f.cell_id.values == g.cell_id.values).all()
    keep = M.training_mask(g, y)  # all labels: only for the final models, never inside CV

    cols = M.feature_columns(f)
    cols_ablate = M.feature_columns(f, M.EXPLORATION_BIASED)
    X, Xa = f[cols].to_numpy("float32"), f[cols_ablate].to_numpy("float32")
    comps = M.baseline_components(f)
    base = M.baseline_score(comps)
    base_ablate = M.baseline_score(M.baseline_components(f, M.EXPLORATION_BIASED))

    scorers = {
        "baseline": fixed_scorer(base),
        "logreg": ml_scorer(M.make_lr, X, y, g),
        "gboost": ml_scorer(M.make_hgb, X, y, g),
        "gboost_mono": ml_scorer(M.make_hgb_mono, X, y, g),
        "ga_comprehensive": fixed_scorer(ga.ga_comprehensive_final),
        "ga_coverage": fixed_scorer(ga.ga_coverage_final),
        # honesty checks
        "baseline_no_explored_proxies": fixed_scorer(base_ablate),
        "logreg_no_explored_proxies": ml_scorer(M.make_lr, Xa, y, g),
        "gboost_mono_no_explored_proxies": ml_scorer(M.make_hgb_mono, Xa, y, g),
    }
    for k in M.COMPONENTS:  # component ablation: what is lost without each ingredient
        idx = [i for i, c in enumerate(cols) if M.component_of(c) != k]
        scorers[f"logreg_without_{k}"] = ml_scorer(M.make_lr, X[:, idx], y, g)

    spatial = folds(g, y, spatial=True)
    per_fold, oof, full = cross_validate(y, scorers, spatial)
    rnd_fold, rnd_oof, _ = cross_validate(y, {k: scorers[k] for k in M.MODELS},
                                    folds(g, y, spatial=False))

    table = []
    for name, s in oof.items():
        fold_auc = per_fold.loc[per_fold.model == name, "auc"]
        table.append({"model": name, "cv": "spatial_block_50km", **metrics(s, y),
                      "auc_fold_mean": fold_auc.mean(), "auc_fold_sd": fold_auc.std()})
    for name, s in rnd_oof.items():
        table.append({"model": name, "cv": "random_CONTRAST_ONLY", **metrics(s, y)})
    table = pd.DataFrame(table)

    # Final models on all labels, for the API; uncertainty = spread of fold models' percentiles.
    final = {name: M.MODELS[name]().fit(X[keep], y[keep]) for name in M.MODELS}
    out = pd.DataFrame({"cell_id": f.cell_id})
    out[[f"comp_{k}" for k in M.COMPONENTS]] = comps.to_numpy()
    out["baseline_score"] = base
    for name, mdl in final.items():
        out[f"{name}_score"] = (100 * mdl.predict_proba(X)[:, 1]).astype("float32")
    for name in ("baseline", *M.MODELS):
        out[f"{name}_pct"] = (100 * pct_rank(out[f"{name}_score"])).astype("float32")
    for name in M.MODELS:
        out[f"{name}_pct_sd"] = (100 * np.std(full[name], axis=0)).astype("float32")
    out["fold"] = -1
    for k, (_, te) in enumerate(spatial):
        out.loc[te, "fold"] = k
    for name in ("baseline", *M.MODELS, "ga_comprehensive", "ga_coverage"):
        out[f"oof_{name}_pct"] = (100 * oof[name]).astype("float32")
    return table, per_fold, out, final, cols, oof, y, spatial


def plot_curves(oof, y, path):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    styles = {"logreg": "-", "gboost": "-", "gboost_mono": "-", "baseline": "-", "ga_comprehensive": "--", "ga_coverage": "--"}
    for name, ls in styles.items():
        a, c = success_curve(oof[name], y)
        ax.plot(a * 100, c * 100, ls, label=f"{name} (10%: {capture_at(oof[name], y, .1):.0%})")
    ax.plot([0, 100], [0, 100], ":", c="grey", label="random search")
    for a in AREAS:
        ax.axvline(a * 100, c="#eee", zorder=0)
    ax.set(xlabel="% of area searched (highest score first)", ylabel="% of held-out deposits captured",
           title=f"Success-rate curves, 50 km spatial block CV (n={int(y.sum())} positive cells)", xlim=(0, 100), ylim=(0, 101))
    ax.title.set_fontsize(10)
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(path, dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    table, per_fold, scores, final, cols, oof, y, spatial = run()
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print("\npositives per spatial fold:", [int(y[te].sum()) for _, te in spatial])

    scores.to_parquet(PROC / "scores.parquet", index=False)
    (PROC / "models").mkdir(exist_ok=True)
    for name, mdl in final.items():
        joblib.dump({"model": mdl, "columns": cols}, PROC / "models" / f"{name}.joblib")
    table.to_csv(ROOT / "reports/validation.csv", index=False)
    per_fold.to_csv(ROOT / "reports/validation_folds.csv", index=False)
    (ROOT / "reports/validation.json").write_text(json.dumps(
        {"block_km": BLOCK_M / 1000, "n_folds": N_FOLDS, "n_positive_cells": int(y.sum()),
         "results": table.to_dict(orient="records")}, indent=2, default=float))
    plot_curves(oof, y, ROOT / "reports/figures/success_rate.png")
    print("wrote scores.parquet, models/, reports/validation.*, figures/success_rate.png")
