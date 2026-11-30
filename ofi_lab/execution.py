"""Historical order-book replay for execution research.

Child orders are executed against the recorded LOBSTER book:
  * marketable orders walk the visible ask (bid) levels prevailing at the decision time;
  * passive orders join the back of the queue at the best bid (ask). They are filled once
    the volume executed at their price exceeds the queue that was ahead of them on arrival
    (cancellations ahead of us are ignored, which is conservative), or at once if a later
    trade prints *through* their price. Any unfilled remainder is sent as a marketable
    order at the end of the slot.
The replay does not let our orders alter the recorded book (no feedback). Section notes in
the report discuss why this matters little for the comparisons made here."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .data import split_book, PRICE_SCALE


@dataclass
class Fill:
    time: float
    price: float        # dollars
    qty: float
    mid: float          # mid (dollars) prevailing at the fill
    liquidity: str      # "aggressive" | "passive"


class Replay:
    def __init__(self, msg: pd.DataFrame, book: np.ndarray):
        self.t = msg["time"].values
        self.ap, self.asz, self.bp, self.bsz = split_book(book)
        ex = msg["type"].isin([4, 5]).values
        self.ex_t = self.t[ex]
        self.ex_p = msg["price"].values[ex].astype(float)
        self.ex_q = msg["size"].values[ex].astype(float)
        self.ex_dir = msg["dir"].values[ex]       # side of the resting order that was hit

    def idx(self, s: float) -> int:
        return int(np.searchsorted(self.t, s, side="right") - 1)

    def mid(self, s: float) -> float:
        i = self.idx(s)
        return (self.ap[i, 0] + self.bp[i, 0]) / 2 / PRICE_SCALE

    def half_spread_bps(self, s: float) -> float:
        i = self.idx(s)
        return (self.ap[i, 0] - self.bp[i, 0]) / (self.ap[i, 0] + self.bp[i, 0]) * 1e4

    def market(self, side: int, qty: float, s: float) -> Fill:
        """Marketable order at time s that walks the visible book."""
        i = self.idx(s)
        px, sz = (self.ap[i], self.asz[i]) if side > 0 else (self.bp[i], self.bsz[i])
        take = np.minimum(sz, np.maximum(qty - np.concatenate([[0], np.cumsum(sz)[:-1]]), 0))
        left = qty - take.sum()
        cost = (take * px).sum()
        if left > 0:      # beyond ten visible levels: price the rest one level-gap further out
            gap = abs(px[-1] - px[-2])
            cost += left * (px[-1] + side * gap)
        mid = (self.ap[i, 0] + self.bp[i, 0]) / 2
        return Fill(s, cost / qty / PRICE_SCALE, qty, mid / PRICE_SCALE, "aggressive")

    def passive(self, side: int, qty: float, s: float, window: float):
        """Join the queue at the best bid (buy) / ask (sell) at time s; fill as described in the
        module docstring within (s, s + window]; send any remainder as a marketable order."""
        i = self.idx(s)
        if side > 0:
            P, ahead = self.bp[i, 0], self.bsz[i, 0]
        else:
            P, ahead = self.ap[i, 0], self.asz[i, 0]
        a, b = np.searchsorted(self.ex_t, s, side="right"), np.searchsorted(self.ex_t, s + window, side="right")
        d, p, q, tt = self.ex_dir[a:b], self.ex_p[a:b], self.ex_q[a:b], self.ex_t[a:b]
        rest = 1 if side > 0 else -1                  # resting side that a counterparty hits
        at = (d == rest) & (p == P)
        thr = (d == rest) & ((p < P) if side > 0 else (p > P))
        filled, ft = 0.0, None
        cum_at = np.cumsum(np.where(at, q, 0.0))
        got = np.clip(cum_at - ahead, 0, qty)         # our fills from executions at our price
        k_thr = np.argmax(thr) if thr.any() else None
        if k_thr is not None:
            got[k_thr:] = qty                          # a trade-through clears our level
        if got.size and got[-1] > 0:
            filled = float(got[-1])
            ft = float(tt[int(np.argmax(got >= filled))])
        fills = []
        if filled > 0:
            fills.append(Fill(ft, P / PRICE_SCALE, filled, self.mid(ft), "passive"))
        if qty - filled > 0:
            fills.append(self.market(side, qty - filled, s + window))
        return fills


# ----------------------------------------------------------------------------- schedules
def ac_schedule(X: int, N: int, kT: float) -> np.ndarray:
    """Almgren-Chriss child sizes over N equal slots: x(t) = X sinh(k(T-t))/sinh(kT).
    kT = 0 gives TWAP. Returns integer child sizes summing to X."""
    tt = np.linspace(0, 1, N + 1)
    x = X * (1 - tt) if kT == 0 else X * np.sinh(kT * (1 - tt)) / np.sinh(kT)
    n = -np.diff(x)
    ni = np.floor(n).astype(int)
    ni[np.argsort(-(n - ni))[: X - ni.sum()]] += 1
    return ni


def run_order(rp: Replay, strategy: str, side: int, X: int, s0: float, N: int, dt: float,
              pred=None, params=None):
    """Execute one parent order; returns a list of Fill."""
    params = params or {}
    c = X // N
    slots = [s0 + k * dt for k in range(N)]
    fills = []
    if strategy == "sweep":
        return [rp.market(side, X, s0)]
    if strategy == "twap":
        return [rp.market(side, c, s) for s in slots]
    if strategy == "twap_passive":
        for s in slots: fills += rp.passive(side, c, s, dt)
        return fills
    if strategy.startswith("ac"):
        for s, n in zip(slots, ac_schedule(X, N, params["kT"])):
            if n > 0: fills.append(rp.market(side, n, s))
        return fills
    if strategy == "signal_timing":
        # act only on strong signals: |forecast| above theta half-spreads
        owed = N
        for k, s in enumerate(slots):
            R = N - k
            z = side * pred(s) / max(rp.half_spread_bps(s), 1e-9)   # > 0: price expected to move against us
            n = 1
            if z > params["theta"]: n = 2 if owed > R - 1 else 1
            elif z < -params["theta"]: n = 0
            n = int(min(owed, max(n, owed - (R - 1))))     # always able to finish by the last slot
            if n > 0: fills.append(rp.market(side, n * c, s))
            owed -= n
        return fills
    if strategy == "signal_passive":
        # rest passively unless the forecast adverse move exceeds kappa half-spreads
        for s in slots:
            z = side * pred(s) / max(rp.half_spread_bps(s), 1e-9)
            if z > params["kappa"]: fills.append(rp.market(side, c, s))
            else: fills += rp.passive(side, c, s, dt)
        return fills
    if strategy == "signal_combined":
        # timing rule decides how many children to send; passive/aggressive rule decides how
        owed = N
        for k, s in enumerate(slots):
            R = N - k
            z = side * pred(s) / max(rp.half_spread_bps(s), 1e-9)
            n = 1
            if z > params["theta"]: n = 2 if owed > R - 1 else 1
            elif z < -params["theta"]: n = 0
            n = int(min(owed, max(n, owed - (R - 1))))
            if n > 0:
                if z > params["kappa"]: fills.append(rp.market(side, n * c, s))
                else: fills += rp.passive(side, n * c, s, dt)
            owed -= n
        return fills
    raise ValueError(strategy)
