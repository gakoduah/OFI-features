"""Inference helpers: OLS, Newey-West covariance, Clark-West test, R^2."""
from __future__ import annotations
import numpy as np
from math import erfc, sqrt


def ols(X, y):
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return beta, y - X1 @ beta, X1


def nw_cov(X1, resid, L=10):
    """Newey-West (Bartlett) covariance of OLS coefficients."""
    Xu = X1 * resid[:, None]
    S = Xu.T @ Xu
    for l in range(1, L + 1):
        G = Xu[l:].T @ Xu[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    XtXi = np.linalg.inv(X1.T @ X1)
    return XtXi @ S @ XtXi


def nw_var_mean(x, L=10):
    """Newey-West variance of the sample mean of x."""
    x = np.asarray(x, float); n = len(x); u = x - x.mean()
    s = u @ u / n
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * (u[l:] @ u[:-l]) / n
    return s / n


def r2(y, yhat):
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))


def clark_west(y, yhat_small, yhat_big, L=10):
    """Clark-West (2007) statistic for nested forecasts; one-sided p-value."""
    e1, e2 = y - yhat_small, y - yhat_big
    f = e1 ** 2 - (e2 ** 2 - (yhat_small - yhat_big) ** 2)
    stat = f.mean() / np.sqrt(nw_var_mean(f, L))
    return float(stat), float(0.5 * erfc(stat / sqrt(2)))


def block_bootstrap_mean(values, blocks, n_boot=5000, seed=0):
    """Percentile CI for the mean, resampling whole blocks (e.g. time windows)."""
    values = np.asarray(values, float); blocks = np.asarray(blocks)
    ub = np.unique(blocks)
    groups = [values[blocks == b] for b in ub]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for k in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        means[k] = np.concatenate([groups[i] for i in pick]).mean()
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
