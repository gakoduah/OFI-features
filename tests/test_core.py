import numpy as np
import pandas as pd
import pytest
from ofi_lab.features import level_ofi, event_ofi, grid, state_index
from ofi_lab.stats import ols, nw_cov, r2, nw_var_mean
from ofi_lab.tca import spread_decomposition, implementation_shortfall
from ofi_lab.data import audit


def test_ofi_cases():
    # bid: same level +50, improves, falls ; ask unchanged
    pb = np.array([100, 100, 101, 100.]); qb = np.array([10, 60, 5, 30.])
    pa = np.full(4, 103.); qa = np.full(4, 20.)
    e = level_ofi(pb, qb, pa, qa)
    assert e.tolist() == [0, 50, 5, -5]          # +size change, +new queue, -old queue


def test_ofi_ask_side_sign():
    pb = np.full(3, 100.); qb = np.full(3, 10.)
    pa = np.array([103, 102, 103.]); qa = np.array([20, 7, 9.])
    e = level_ofi(pb, qb, pa, qa)
    assert e.tolist() == [0, -7, 7]               # ask improves -> selling pressure


def _toy():
    t = np.array([0.2, 0.7, 1.1, 1.5, 2.9, 3.0])
    msg = pd.DataFrame({"time": t, "type": [1, 1, 4, 3, 1, 1], "oid": range(6),
                        "size": [5, 5, 3, 2, 4, 1], "price": [1] * 6, "dir": [1, -1, -1, 1, 1, 1]})
    book = np.zeros((6, 40))
    for i in range(6):
        for m in range(10):
            book[i, 4 * m:4 * m + 4] = [10_100 + 100 * m, 10 + i, 10_000 - 100 * m, 20 + 2 * i]
    return msg, book


def test_grid_buckets_sum_to_total_and_are_causal():
    msg, book = _toy()
    g = grid(msg, book, start=1, end=5, step=1.0)
    E = event_ofi(book)
    # buckets (0,1],(1,2],(2,3],(3,4]: total OFI over grid = all events after t=0.0
    assert np.allclose(g[[f"ofi{m}" for m in range(1, 11)]].sum().values, E.sum(0))
    # state at s=3 must be the event at t=3.0 (last event <= s), never a later one
    assert g.loc[3.0, "qa"] == book[5, 1]
    # buyer-initiated execution of 3 shares (resting sell, dir=-1) falls in (1,2]
    assert g.loc[2.0, "signed_vol"] == 3


def test_state_index():
    t = np.array([1.0, 2.0, 2.0, 5.0])
    assert state_index(t, np.array([0.5, 2.0, 4.9, 6.0])).tolist() == [-1, 2, 2, 3]


def test_spread_identity():
    rng = np.random.default_rng(1)
    n = 500
    s = rng.choice([-1, 1], n); m0 = 100 + rng.normal(0, 1, n)
    p = m0 + s * 0.05; mh = m0 + rng.normal(0, .1, n); w = rng.integers(1, 100, n)
    d = spread_decomposition(s, p, m0, mh, w)
    assert d["effective_bps"] == pytest.approx(d["realized_bps"] + d["impact_bps"])
    assert d["effective_bps"] > 0


def test_implementation_shortfall():
    fills = pd.DataFrame({"order_id": [1, 1, 2], "side": [1, 1, -1], "arrival_mid": [100, 100, 50.],
                          "price": [100.02, 100.06, 49.99], "qty": [100, 100, 10], "mid_at_fill": [100.01, 100.05, 50.]})
    out = implementation_shortfall(fills)
    assert out.loc[1, "is_bps"] == pytest.approx(4.0)        # VWAP 100.04 vs 100
    assert out.loc[1, "timing_bps"] == pytest.approx(3.0)
    assert out.loc[2, "is_bps"] == pytest.approx(2.0)        # sold 1 cent below a 50 mid


def test_nw_reduces_to_white_and_recovers_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000); y = 2 + 3 * x + rng.normal(size=4000)
    b, e, X1 = ols(x, y)
    assert b[1] == pytest.approx(3, abs=0.05)
    white = np.linalg.inv(X1.T @ X1) @ ((X1 * e[:, None]).T @ (X1 * e[:, None])) @ np.linalg.inv(X1.T @ X1)
    assert np.allclose(nw_cov(X1, e, L=0), white)
    assert r2(y, X1 @ b) > 0.85


def test_nw_var_mean_iid():
    x = np.random.default_rng(3).normal(size=20000)
    assert nw_var_mean(x, L=0) == pytest.approx(x.var() / len(x))


def test_audit_detects_crossed_book():
    msg, book = _toy()
    assert audit(msg, book)["crossed_or_locked"] == 0
    book[2, 0] = book[2, 2]          # ask == bid
    assert audit(msg, book)["crossed_or_locked"] == 1
