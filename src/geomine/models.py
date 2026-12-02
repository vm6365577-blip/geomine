"""Part 3: the transparent baseline and the data-driven models.

Baseline (no training, no deposit knowledge):
  component_k = mean of that component's proxies, rescaled to 0-1 by its regional max
  score       = 100 * prod_k ((c_k + EPS) / (1 + EPS)) ** w_k      (weighted geometric mean)
  Equal proxy weights on purpose: GA's weights were tuned while building GA's map,
  which was made with knowledge of the deposits.

Data-driven: monotone gradient boosting (main model), plus plain gradient boosting and
logistic regression as contrasts, all trained positive-vs-unlabelled. Unlabelled cells within BUFFER_CELLS of a
deposit are left out of training: they may be unmapped extensions, not barren ground.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
COMPONENTS = ["source", "energy", "pathway", "deposition"]
COMPONENT_WEIGHTS = {k: 0.25 for k in COMPONENTS}
EPS = 0.01  # floor so one empty component lowers the score sharply but log() stays finite
DUPLICATE = "T1A"  # identical to S4 (GA reused the layer); counted once, under source
# Proxies partly mapped because of exploration around known deposits; used in the ablation.
EXPLORATION_BIASED = ("S4", "T1A", "S5")
BUFFER_CELLS = 2  # 4 km at 2 km cells


def feature_columns(df: pd.DataFrame, drop_codes: tuple[str, ...] = ()) -> list[str]:
    drop = {DUPLICATE, *drop_codes}
    return [c for c in df.columns if "__" in c and c.split("__")[1].split("_")[0] not in drop]


def component_of(col: str) -> str:
    return col.split("__")[0]


# ---------- baseline ----------

def baseline_components(f: pd.DataFrame, drop_codes: tuple[str, ...] = ()) -> pd.DataFrame:
    cols = feature_columns(f, drop_codes)
    out = {}
    for k in COMPONENTS:
        mean = f[[c for c in cols if component_of(c) == k]].mean(axis=1)
        out[k] = (mean / mean.max()).astype("float32")
    return pd.DataFrame(out, index=f.index)


def baseline_score(comps: pd.DataFrame) -> pd.Series:
    log_s = sum(w * np.log((comps[k] + EPS) / (1 + EPS)) for k, w in COMPONENT_WEIGHTS.items())
    return (100 * np.exp(log_s)).astype("float32")


# ---------- data-driven ----------

def make_lr():
    # C fixed, not tuned on labels, so nothing label-fitted can see a test block (leakage rule 4).
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))


def make_hgb():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          min_samples_leaf=200, class_weight="balanced", random_state=0)


class MonotoneHGB(HistGradientBoostingClassifier):
    """Geology prior: every GA proxy marks a favourable ingredient, so more of it may only
    raise the score. Stops the model learning "fault nearby = worse" from two clusters."""

    def fit(self, X, y, sample_weight=None):
        self.monotonic_cst = [1] * X.shape[1]
        return super().fit(X, y, sample_weight)


def make_hgb_mono():
    return MonotoneHGB(**make_hgb().get_params())


MODELS = {"logreg": make_lr, "gboost": make_hgb, "gboost_mono": make_hgb_mono}


def training_mask(grid: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """False for unlabelled cells within BUFFER_CELLS (Chebyshev) of a positive cell."""
    pos = grid.loc[y == 1, ["row", "col"]].to_numpy()
    rc = grid[["row", "col"]].to_numpy()
    near = np.zeros(len(grid), bool)
    for r, c in pos:
        near |= (np.abs(rc[:, 0] - r) <= BUFFER_CELLS) & (np.abs(rc[:, 1] - c) <= BUFFER_CELLS)
    return ~(near & (y == 0))
