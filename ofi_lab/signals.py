"""Short-horizon return forecasting from order-book features, evaluated walk-forward."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .features import grid, add_features, target
from .data import load

TICKERS = ["AAPL", "AMZN", "GOOG", "INTC", "MSFT"]
CROSS_COLS = ["ofi1_n", "ret1", "ofi1_5s"]
SPLIT = 45900              # 12:45, start of the afternoon test period


def build_panel(data_dir: str, tickers=TICKERS):
    """Per-stock feature frames on a common 1-second grid, with cross-asset features."""
    grids, feats = {}, {}
    for tk in tickers:
        msg, book = load(data_dir, tk)
        grids[tk] = grid(msg, book)
        feats[tk] = add_features(grids[tk])
    panel = {}
    for tk in tickers:
        F = feats[tk].copy()
        for other in tickers:
            if other == tk: continue
            for c in CROSS_COLS:
                F[f"x_{other}_{c}"] = feats[other][c]
        panel[tk] = F
    return grids, panel


def models():
    return {
        "OFI only (OLS)": ("ofi1_n", LinearRegression()),
        "All features (ridge)": (None, make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
        "All features (GBM)": (None, HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.03, max_depth=3, min_samples_leaf=500,
            l2_regularization=5.0, random_state=0)),   # chosen on a morning-only validation split
    }


def _xy(F, y, cols):
    d = F[cols].join(y.rename("y")).replace([np.inf, -np.inf], np.nan).dropna()
    return d[cols], d["y"]


def fit_predict(model_key, F_tr, y_tr, F_te):
    col, mdl = models()[model_key]
    cols = [col] if col else list(F_tr.columns)
    lo, hi = np.percentile(y_tr, [0.5, 99.5])            # winsorize training target only
    mdl.fit(F_tr[cols].values, np.clip(y_tr.values, lo, hi))
    return mdl.predict(F_te[cols].values), mdl, cols


def walk_forward(F, g, h, first_test=39600, block=1800, end=57600):
    """Expanding-window walk-forward. Training rows satisfy s <= test_start - h - 1, so no
    training target overlaps the test block. Returns a frame of out-of-sample predictions."""
    y = target(g, h)
    cols = list(F.columns)
    X, Y = _xy(F, y, cols)
    rows = []
    for b0 in range(first_test, end, block):
        tr = X.index <= b0 - h - 1
        te = (X.index >= b0) & (X.index < b0 + block)
        if te.sum() == 0: continue
        out = pd.DataFrame({"y": Y[te]}, index=X.index[te])
        for key in models():
            out[key], _, _ = fit_predict(key, X[tr], Y[tr], X[te])
        rows.append(out)
    return pd.concat(rows)


def metrics(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    nz = y != 0
    conf = np.abs(yhat) >= np.quantile(np.abs(yhat), 0.8)
    m = nz & conf
    return {"oos_r2": float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)),
            "ic": float(np.corrcoef(y, yhat)[0, 1]),
            "hit_rate": float(np.mean(np.sign(yhat[nz]) == np.sign(y[nz]))),
            "hit_rate_top20": float(np.mean(np.sign(yhat[m]) == np.sign(y[m])))}
