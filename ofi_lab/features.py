"""Order flow imbalance and a regular one-second feature grid."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .data import split_book, PRICE_SCALE, TICK


def level_ofi(price_b, size_b, price_a, size_a) -> np.ndarray:
    """Per-event OFI contribution e_n = dW^b_n - dW^a_n (Cont, Kukanov & Stoikov 2014)
    for one book level. Inputs are aligned 1-d arrays (state after each event)."""
    pb0, qb0 = np.roll(price_b, 1), np.roll(size_b, 1)
    pa0, qa0 = np.roll(price_a, 1), np.roll(size_a, 1)
    dWb = np.where(price_b > pb0, size_b, np.where(price_b < pb0, -qb0, size_b - qb0))
    dWa = np.where(price_a < pa0, size_a, np.where(price_a > pa0, -qa0, size_a - qa0))
    e = dWb - dWa
    e[0] = 0.0
    return e


def event_ofi(book: np.ndarray, levels: int = 10) -> np.ndarray:
    """(n_events, levels) matrix of per-event OFI at each level."""
    ap, asz, bp, bsz = split_book(book)
    return np.column_stack([level_ofi(bp[:, m], bsz[:, m], ap[:, m], asz[:, m]) for m in range(levels)])


def state_index(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Index of the last event with time <= s (book state prevailing at time s)."""
    return np.searchsorted(t, s, side="right") - 1


def grid(msg: pd.DataFrame, book: np.ndarray, start: float = 34201, end: float = 57600,
         step: float = 1.0) -> pd.DataFrame:
    """Regular grid of bucket end-times s; bucket = (s - step, s]. Each row holds the OFI
    accumulated in the bucket at every level, signed executed volume, and the book state at s.
    Everything in a row is known at time s, so features built from rows <= s are causal."""
    t = msg["time"].values
    s = np.arange(start, end, step)
    E = event_ofi(book)
    cum = np.vstack([np.zeros(E.shape[1]), np.cumsum(E, axis=0)])
    i_end = state_index(t, s)
    i_beg = state_index(t, s - step)
    ofi = cum[i_end + 1] - cum[i_beg + 1]
    ap, asz, bp, bsz = split_book(book)
    ex = msg["type"].isin([4, 5]).values
    signed = np.where(ex, -msg["dir"].values * msg["size"].values, 0.0)   # + buyer-initiated
    cs = np.concatenate([[0.0], np.cumsum(signed)])
    cv = np.concatenate([[0.0], np.cumsum(np.where(ex, msg["size"].values, 0.0))])
    df = pd.DataFrame({f"ofi{m+1}": ofi[:, m] for m in range(E.shape[1])}, index=pd.Index(s, name="s"))
    df["signed_vol"] = cs[i_end + 1] - cs[i_beg + 1]
    df["volume"] = cv[i_end + 1] - cv[i_beg + 1]
    df["ask"], df["bid"] = ap[i_end, 0], bp[i_end, 0]
    df["qa"], df["qb"] = asz[i_end, 0], bsz[i_end, 0]
    df["depth5_a"], df["depth5_b"] = asz[i_end, :5].sum(1), bsz[i_end, :5].sum(1)
    df["mid"] = (df["ask"] + df["bid"]) / 2 / PRICE_SCALE          # dollars
    df["spread_ticks"] = (df["ask"] - df["bid"]) / TICK
    return df


def add_features(g: pd.DataFrame) -> pd.DataFrame:
    """Causal predictive features from a grid (all use information up to s only)."""
    f = pd.DataFrame(index=g.index)
    depth = (g["qa"] + g["qb"]) / 2
    dbar = depth.rolling(300, min_periods=30).mean()
    f["qi"] = (g["qb"] - g["qa"]) / (g["qb"] + g["qa"])
    f["di5"] = (g["depth5_b"] - g["depth5_a"]) / (g["depth5_b"] + g["depth5_a"])
    for m in (1, 2, 3, 5, 10):
        f[f"ofi{m}_n"] = g[f"ofi{m}"] / dbar
    f["ofi_deep_n"] = g[[f"ofi{m}" for m in range(2, 11)]].sum(1) / dbar
    o1 = g["ofi1"] / dbar
    f["ofi1_5s"] = o1.rolling(5).sum()
    f["ofi1_30s"] = o1.rolling(30).sum()
    f["flow_n"] = g["signed_vol"] / dbar
    f["flow_30s"] = (g["signed_vol"] / dbar).rolling(30).sum()
    r1 = np.log(g["mid"]).diff() * 1e4
    f["ret1"] = r1
    f["ret5"] = r1.rolling(5).sum()
    f["ret30"] = r1.rolling(30).sum()
    f["vol30"] = r1.rolling(30).std()
    f["spread_ticks"] = g["spread_ticks"]
    f["spread_bps"] = (g["ask"] - g["bid"]) / (g["ask"] + g["bid"]) * 2e4
    f["log_depth"] = np.log(depth)
    f["tod"] = (g.index.values - 34200) / 23400
    return f


def target(g: pd.DataFrame, h: int) -> pd.Series:
    """Mid-price change from s to s+h seconds, in bps (requires a 1-second grid)."""
    m = g["mid"]
    return (m.shift(-h) / m - 1) * 1e4


def integrated_weights(Z: np.ndarray) -> np.ndarray:
    """Leading principal component of standardized level OFIs (sign: positive mean)."""
    Zs = (Z - Z.mean(0)) / Z.std(0)
    w, V = np.linalg.eigh(np.cov(Zs.T))
    v = V[:, -1]
    return v if v.mean() >= 0 else -v
