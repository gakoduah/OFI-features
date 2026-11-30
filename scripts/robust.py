"""Robustness checks: HAC Clark-West, smoothed-depth pre-trade impact model,
and break-even transaction cost of the cross-asset strategy.
Run: python3 robust.py xi_data"""
import sys, glob, json
import numpy as np, pandas as pd
from math import erfc, sqrt

D = sys.argv[1] if len(sys.argv) > 1 else "xi_data"
TICKERS = ["AAPL", "AMZN", "GOOG", "INTC", "MSFT"]

def nw_var_mean(x, L=10):
    x = np.asarray(x, float); n = len(x); u = x - x.mean(); s = u @ u / n
    for l in range(1, L + 1): s += 2 * (1 - l / (L + 1)) * (u[l:] @ u[:-l]) / n
    return s / n

def load(tk):
    m = pd.read_csv(glob.glob(f"{D}/{tk}_*_message_10.csv")[0], header=None,
                    names=["time", "type", "oid", "size", "price", "dir"])
    b = pd.read_csv(glob.glob(f"{D}/{tk}_*_orderbook_10.csv")[0], header=None).values.astype(float)
    t = m["time"].values
    def lvl(k): o = 4 * (k - 1); return b[:, o], b[:, o + 1], b[:, o + 2], b[:, o + 3]
    def ofi(k):
        ap, asz, bp, bsz = lvl(k)
        dWb = np.where(bp > np.roll(bp, 1), bsz, np.where(bp < np.roll(bp, 1), -np.roll(bsz, 1), bsz - np.roll(bsz, 1)))
        dWa = np.where(ap < np.roll(ap, 1), asz, np.where(ap > np.roll(ap, 1), -np.roll(asz, 1), asz - np.roll(asz, 1)))
        e = dWb - dWa; e[0] = 0; return e
    E = np.column_stack([ofi(k) for k in range(1, 11)])
    a1, as1, b1, bs1 = lvl(1)
    df = pd.DataFrame(E, columns=[f"o{k}" for k in range(1, 11)])
    df["bk"] = np.floor(t).astype(int); df["mid"] = (a1 + b1) / 2 / 1e4; df["dep"] = (as1 + bs1) / 2
    g = df.groupby("bk").agg({**{f"o{k}": "sum" for k in range(1, 11)}, "mid": ["first", "last"], "dep": "first"})
    g.columns = [f"o{k}" for k in range(1, 11)] + ["mf", "ml", "d0"]
    g = g.iloc[1:-1]
    Z = g[[f"o{k}" for k in range(1, 11)]].values; Zs = (Z - Z.mean(0)) / Z.std(0)
    w, V = np.linalg.eigh(np.cov(Zs.T)); pc1 = V[:, -1]; pc1 = pc1 if pc1.mean() >= 0 else -pc1
    g["ofi"] = Zs @ pc1
    g["ret"] = (g["ml"] - g["mf"]) / g["mf"] * 1e4
    return g

res = {}
S = {tk: load(tk) for tk in TICKERS}

# --- HAC Clark-West (same design as ofi_rigor.py, Newey-West variance of f) ---
idx = sorted(set.intersection(*[set(S[tk].index) for tk in TICKERS]))
X = np.column_stack([((S[tk].loc[idx, "ofi"] - S[tk].loc[idx, "ofi"].mean()) / S[tk].loc[idx, "ofi"].std()).values for tk in TICKERS])
ret = {tk: ((S[tk].loc[idx, "ret"] - S[tk].loc[idx, "ret"].mean()) / S[tk].loc[idx, "ret"].std()).values for tk in TICKERS}
half = len(idx) // 2
def fp(Xtr, ytr, Xte):
    A = np.column_stack([np.ones(len(Xtr)), Xtr]); bcoef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return np.column_stack([np.ones(len(Xte)), Xte]) @ bcoef
cw = {}
for i, tk in enumerate(TICKERS):
    yn = ret[tk][1:]; Xl = X[:-1]
    p1 = fp(Xl[:half, i:i + 1], yn[:half], Xl[half:, i:i + 1]); p2 = fp(Xl[:half], yn[:half], Xl[half:])
    e1 = yn[half:] - p1; e2 = yn[half:] - p2
    f = e1 ** 2 - (e2 ** 2 - (p1 - p2) ** 2)
    t_iid = f.mean() / (f.std(ddof=1) / np.sqrt(len(f))); t_hac = f.mean() / np.sqrt(nw_var_mean(f))
    cw[tk] = {"CW_iid": float(t_iid), "CW_HAC": float(t_hac), "p_HAC_onesided": float(0.5 * erfc(t_hac / sqrt(2)))}
res["clark_west_hac"] = cw

# --- pre-trade impact model: constant vs depth-scaled, with smoothed depth ---
pre = {}
for tk in TICKERS:
    g = S[tk].copy()
    g["dsm"] = g["d0"].rolling(300, min_periods=60).mean().shift(1)   # prior 5-minute average depth (known pre-trade)
    g["y"] = g["ret"]; g["raw"] = g[["o1"]].values[:, 0]
    g = g.dropna()
    tr = g[g.index < 45900]; te = g[g.index >= 45900]
    def r2(y, yh): return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))
    y = te["y"].values
    out = {}
    for name, f in [("constant", lambda d: d["raw"]),
                    ("instant_depth", lambda d: d["raw"] / d["d0"]),
                    ("smoothed_depth", lambda d: d["raw"] / d["dsm"])]:
        yh = fp(f(tr).values.reshape(-1, 1), tr["y"].values, f(te).values.reshape(-1, 1))
        out[name] = {"oos_R2": r2(y, yh), "oos_MAE_bps": float(np.mean(np.abs(y - yh)))}
    pre[tk] = out
res["pre_trade_models"] = pre

adv = json.load(open("outputs/adv.json"))["economic"]
res["break_even_cost_bps_per_unit"] = {tk: adv[tk]["gross_bps_mean"] / adv[tk]["turnover"] for tk in TICKERS}
json.dump(res, open("outputs/robust.json", "w"), indent=2)
print(json.dumps(res, indent=2))
