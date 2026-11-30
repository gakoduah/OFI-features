"""Transaction-cost analysis: spread decomposition and implementation shortfall."""
from __future__ import annotations
import numpy as np
import pandas as pd


def spread_decomposition(sign, price, mid0, mid_h, weight=None) -> dict:
    """Effective = realized + impact half-spreads (bps), volume-weighted.
    sign: +1 buyer-initiated, -1 seller-initiated."""
    sign, price, mid0, mid_h = map(lambda a: np.asarray(a, float), (sign, price, mid0, mid_h))
    w = np.ones_like(price) if weight is None else np.asarray(weight, float)
    eff = sign * (price - mid0) / mid0 * 1e4
    real = sign * (price - mid_h) / mid0 * 1e4
    imp = sign * (mid_h - mid0) / mid0 * 1e4
    avg = lambda x: float(np.sum(w * x) / np.sum(w))
    return {"effective_bps": avg(eff), "realized_bps": avg(real), "impact_bps": avg(imp)}


def implementation_shortfall(fills: pd.DataFrame) -> pd.DataFrame:
    """Per-order implementation shortfall (bps, positive = cost) and its decomposition.

    fills columns: order_id, side (+1 buy / -1 sell), arrival_mid, price, qty, mid_at_fill.
    IS = execution cost (price vs mid at fill: spread paid or earned, book walking)
       + timing cost  (mid at fill vs arrival mid: drift and adverse selection)."""
    f = fills.copy()
    f["notional_w"] = f["qty"]
    f["exec_bps"] = f["side"] * (f["price"] - f["mid_at_fill"]) / f["arrival_mid"] * 1e4
    f["timing_bps"] = f["side"] * (f["mid_at_fill"] - f["arrival_mid"]) / f["arrival_mid"] * 1e4
    g = f.groupby("order_id")
    out = pd.DataFrame({
        "qty": g["qty"].sum(),
        "exec_bps": g.apply(lambda d: np.average(d["exec_bps"], weights=d["qty"]), include_groups=False),
        "timing_bps": g.apply(lambda d: np.average(d["timing_bps"], weights=d["qty"]), include_groups=False),
    })
    out["is_bps"] = out["exec_bps"] + out["timing_bps"]
    return out
