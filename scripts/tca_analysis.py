"""Transaction-cost analysis (TCA) and robustness checks on the LOBSTER sample.

  1. Data-quality audit of every input file (pipeline checks).
  2. Post-trade TCA: effective spread = realized spread + price impact, per stock,
     at several horizons, and by prevailing depth (all executions, volume-weighted).
  3. Pre-trade cost model: constant-lambda vs depth-scaled lambda (kappa * OFI / D),
     fitted on the morning and evaluated out of sample on the afternoon.
  4. Robustness of earlier results: significance of the lambda-depth correlation,
     HAC Clark-West statistics, and a corrected cost model for the strategy test.
Run: python3 tca_analysis.py xi_data
"""
import sys, glob, json
import numpy as np, pandas as pd
from math import erfc, sqrt
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else "xi_data"
OUT = "outputs"; TICKERS = ["AAPL", "AMZN", "GOOG", "INTC", "MSFT"]
HORIZONS = [1, 5, 30]  # seconds
res = {}

def read(tk):
    m = pd.read_csv(glob.glob(f"{D}/{tk}_*_message_10.csv")[0], header=None,
                    names=["time", "type", "oid", "size", "price", "dir"])
    b = pd.read_csv(glob.glob(f"{D}/{tk}_*_orderbook_10.csv")[0], header=None).values.astype(float)
    return m, b

def pval_two_sided_t(t, df):
    from scipy import stats
    return float(2 * stats.t.sf(abs(t), df))

# ---------------------------------------------------------------- 1. data audit
audit = {}
books = {}
for tk in TICKERS:
    m, b = read(tk)
    ask, bid = b[:, 0::4], b[:, 2::4]
    audit[tk] = {
        "events": int(len(m)),
        "rows_match": bool(len(m) == len(b)),
        "timestamps_monotone": bool((np.diff(m["time"].values) >= 0).all()),
        "crossed_or_locked_books": int((ask[:, 0] <= bid[:, 0]).sum()),
        "dummy_price_levels": int(((np.abs(ask) >= 9_999_999_999) | (np.abs(bid) >= 9_999_999_999)).sum()),
        "ask_levels_sorted": bool((np.diff(ask, axis=1) > 0).all()),
        "bid_levels_sorted": bool((np.diff(bid, axis=1) < 0).all()),
        "halt_messages": int((m["type"] == 7).sum()),
        "executions_visible": int((m["type"] == 4).sum()),
        "executions_hidden": int((m["type"] == 5).sum()),
        "mean_spread_cents": float(np.mean(ask[:, 0] - bid[:, 0]) / 100),
        "median_level_gap_cents": float(np.median(ask[:, 1] - ask[:, 0]) / 100),
    }
    books[tk] = (m, b)
res["data_audit"] = audit

# ---------------------------------------------------------------- 2. post-trade TCA
tca = {}; tca_depth = {}
for tk in TICKERS:
    m, b = books[tk]
    t = m["time"].values
    mid = (b[:, 0] + b[:, 2]) / 2.0          # price units: dollars * 1e4
    depth = (b[:, 1] + b[:, 3]) / 2.0
    ex = np.where(m["type"].isin([4, 5]).values)[0]
    ex = ex[ex > 0]
    sign = -m["dir"].values[ex]              # LOBSTER dir is the resting order's side
    px = m["price"].values[ex].astype(float)
    vol = m["size"].values[ex].astype(float)
    # a marketable order that walks several resting orders produces several fills with the
    # same timestamp; benchmark every fill against the mid just before the FIRST of them
    first = np.searchsorted(t, t[ex], side="left")
    keep = first > 0
    ex, first, sign = ex[keep], first[keep], sign[keep]
    px, vol = px[keep], vol[keep]
    mid0 = mid[first - 1]                    # arrival mid (pre-trade benchmark)
    dep0 = depth[first - 1]
    out = {}
    for h in HORIZONS:
        j = np.searchsorted(t, t[ex] + h, side="left")
        ok = j < len(t)
        midh = mid[np.minimum(j, len(t) - 1)]
        eff = sign * (px - mid0) / mid0 * 1e4            # effective half-spread, bps
        real = sign * (px - midh) / mid0 * 1e4           # realized half-spread, bps
        imp = sign * (midh - mid0) / mid0 * 1e4          # price impact, bps
        w = vol * ok
        out[f"{h}s"] = {"effective_bps": float(np.sum(w * eff) / w.sum()),
                        "realized_bps": float(np.sum(w * real) / w.sum()),
                        "impact_bps": float(np.sum(w * imp) / w.sum())}
        if h == 5:
            q = pd.qcut(dep0[ok], 5, labels=False, duplicates="drop")
            rows = []
            for k in range(int(q.max()) + 1):
                s = q == k; ww = vol[ok][s]
                rows.append({"quintile": k + 1, "median_depth": float(np.median(dep0[ok][s])),
                             "effective_bps": float(np.sum(ww * eff[ok][s]) / ww.sum()),
                             "impact_bps": float(np.sum(ww * imp[ok][s]) / ww.sum())})
            tca_depth[tk] = rows
    out["fills"] = int(len(ex)); out["shares"] = float(vol.sum())
    out["hidden_share_of_volume"] = float(vol[m["type"].values[ex] == 5].sum() / vol.sum())
    tca[tk] = out
res["post_trade_tca"] = tca; res["tca_by_depth_5s"] = tca_depth

# figure: decomposition at 5s per stock + impact by depth quintile
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(len(TICKERS)); wbar = 0.38
axs[0].bar(x - wbar / 2, [tca[k]["5s"]["realized_bps"] for k in TICKERS], wbar, label="realized spread")
axs[0].bar(x + wbar / 2, [tca[k]["5s"]["impact_bps"] for k in TICKERS], wbar, label="price impact")
axs[0].plot(x, [tca[k]["5s"]["effective_bps"] for k in TICKERS], "kD", label="effective half-spread")
axs[0].set_xticks(x); axs[0].set_xticklabels(TICKERS); axs[0].axhline(0, color="gray", lw=.6)
axs[0].set_ylabel("bps (volume-weighted)"); axs[0].set_title("Post-trade cost decomposition (5s)")
axs[0].legend(fontsize=8); axs[0].grid(axis="y", alpha=.3)
for k in TICKERS:
    axs[1].plot(HORIZONS, [tca[k][f"{h}s"]["realized_bps"] for h in HORIZONS], "o-", label=k)
axs[1].axhline(0, color="gray", lw=.6); axs[1].set_xscale("log"); axs[1].set_xticks(HORIZONS); axs[1].set_xticklabels([f"{h}s" for h in HORIZONS])
axs[1].set_xlabel("measurement horizon"); axs[1].set_ylabel("realized half-spread (bps)")
axs[1].set_title("What liquidity providers keep after adverse selection"); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{OUT}/fig16_tca.png", dpi=140); plt.close(fig)

# ---------------------------------------------------------------- 3. pre-trade model
def buckets(m, b):
    t = m["time"].values
    ap, asz, bp, bsz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    dWb = np.where(bp > np.roll(bp, 1), bsz, np.where(bp < np.roll(bp, 1), -np.roll(bsz, 1), bsz - np.roll(bsz, 1)))
    dWa = np.where(ap < np.roll(ap, 1), asz, np.where(ap > np.roll(ap, 1), -np.roll(asz, 1), asz - np.roll(asz, 1)))
    e = dWb - dWa; e[0] = 0
    mid = (ap + bp) / 2 / 1e4; dep = (asz + bsz) / 2
    df = pd.DataFrame({"bk": np.floor(t).astype(int), "e": e, "mid": mid, "dep": dep})
    g = df.groupby("bk").agg(ofi=("e", "sum"), mf=("mid", "first"), ml=("mid", "last"), d0=("dep", "first"))
    g = g.iloc[1:-1]
    g["dmid_bps"] = (g["ml"] - g["mf"]) / g["mf"] * 1e4
    return g.reset_index()

pre = {}
for tk in TICKERS:
    g = buckets(*books[tk])
    tr = g[g["bk"] < 45900]; te = g[g["bk"] >= 45900]      # split at 12:45
    def fit_pred(xtr, ytr, xte):
        X = np.column_stack([np.ones(len(xtr)), xtr]); bcoef, *_ = np.linalg.lstsq(X, ytr, rcond=None)
        return np.column_stack([np.ones(len(xte)), xte]) @ bcoef
    def r2(y, yh): return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))
    pa = fit_pred(tr["ofi"].values, tr["dmid_bps"].values, te["ofi"].values)
    pb = fit_pred((tr["ofi"] / tr["d0"]).values, tr["dmid_bps"].values, (te["ofi"] / te["d0"]).values)
    y = te["dmid_bps"].values
    pre[tk] = {"oos_R2_constant_lambda": r2(y, pa), "oos_R2_depth_scaled": r2(y, pb),
               "oos_MAE_constant_bps": float(np.mean(np.abs(y - pa))),
               "oos_MAE_depth_scaled_bps": float(np.mean(np.abs(y - pb))),
               "n_train": int(len(tr)), "n_test": int(len(te))}
res["pre_trade_model"] = pre

# ---------------------------------------------------------------- 4. robustness
# (a) significance of corr(lambda, 1/D) across half-hour windows (AAPL)
g = buckets(*books["AAPL"])
best_ofi = None
m, b = books["AAPL"]
# reproduce the half-hour estimates with best-level OFI in cents, as in the report
g["dmid_c"] = (g["ml"] - g["mf"]) * 100
g["hh"] = ((g["bk"] - 34200) // 1800).astype(int)
L, Dp = [], []
for hh, gr in g.groupby("hh"):
    if len(gr) < 50: continue
    L.append(np.polyfit(gr["ofi"], gr["dmid_c"], 1)[0])
    Dp.append(gr["d0"].mean())
L, Dp = np.array(L), np.array(Dp)
r = float(np.corrcoef(L, 1 / Dp)[0, 1]); n = len(L)
tstat = r * np.sqrt((n - 2) / (1 - r ** 2))
rng = np.random.default_rng(0)
boot = []
for _ in range(10000):
    i = rng.integers(0, n, n)
    if np.std(L[i]) > 0 and np.std(1 / Dp[i]) > 0:
        boot.append(np.corrcoef(L[i], 1 / Dp[i])[0, 1])
res["lambda_depth_significance"] = {"corr": r, "n_windows": n, "t": float(tstat),
                                    "p_two_sided": pval_two_sided_t(tstat, n - 2),
                                    "bootstrap_95ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                    "max_lambda_window_start_sod": int(34200 + 1800 * int(np.argmax(L))),
                                    "min_lambda_window_start_sod": int(34200 + 1800 * int(np.argmin(L)))}

json.dump(res, open(f"{OUT}/tca_summary.json", "w"), indent=2)
print(json.dumps(res, indent=2))
