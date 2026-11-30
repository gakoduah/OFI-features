"""Execution study: implementation shortfall of scheduling and signal-aware strategies on
the replayed LOBSTER books, paired buy/sell design.

  * Parent orders: 5% of the stock's median morning five-minute volume, worked over five
    minutes in 30 ten-second slots; one buy and one sell at every start time.
  * Tuning period 11:00-12:45: decision thresholds of the signal strategies are chosen here,
    using walk-forward (out-of-sample) forecasts.
  * Test period 12:45-15:55: all strategies are evaluated with the chosen thresholds.
Run after signal_study.py: python3 scripts/execution_study.py xi_data"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ofi_lab.data import load
from ofi_lab.execution import Replay, run_order
from ofi_lab.tca import implementation_shortfall
from ofi_lab.stats import block_bootstrap_mean
from ofi_lab.signals import TICKERS, SPLIT

D = sys.argv[1] if len(sys.argv) > 1 else "xi_data"; OUT = "outputs"
N, DT, DUR, PART = 30, 10.0, 300.0, 0.05
TUNE = [39600 + DUR * j for j in range(21)]            # 11:00 ... 12:40 starts
TEST = [SPLIT + DUR * j for j in range(38)]            # 12:45 ... 15:50 starts
GRID = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]                 # thresholds in half-spread units

books, preds, oracle, meta = {}, {}, {}, {}
for tk in TICKERS:
    msg, book = load(D, tk); books[tk] = Replay(msg, book)
    g = pd.read_pickle(f"{OUT}/grid_{tk}.pkl")
    mor = g[g.index < 39600]
    v5 = mor["volume"].groupby(((mor.index - 34201) // DUR).astype(int)).sum()
    c = max(1, int(round(PART * v5.median() / N)))
    meta[tk] = {"child": c, "parent": N * c, "median_5min_volume_morning": float(v5.median())}
    p = pd.read_pickle(f"{OUT}/wf10_{tk}.pkl")
    preds[tk] = lambda s, p=p: float(p.get(s, 0.0))
    fut = (g["mid"].shift(-10) / g["mid"] - 1) * 1e4
    oracle[tk] = lambda s, f=fut: float(f.get(s, 0.0))


def simulate(strats, starts):
    rows, oid = [], 0
    for tk in TICKERS:
        rp, X = books[tk], meta[tk]["parent"]
        for w, s0 in enumerate(starts):
            m0 = rp.mid(s0)
            for side in (+1, -1):
                for name, (strat, prm, src) in strats.items():
                    pred = {"model": preds[tk], "oracle": oracle[tk], None: None}[src]
                    fills = run_order(rp, strat, side, X, s0, N, DT, pred=pred, params=prm)
                    assert abs(sum(f.qty for f in fills) - X) < 1e-9
                    rows += [(oid, tk, w, side, name, s0, m0, f.time, f.price, f.qty, f.mid, f.liquidity) for f in fills]
                    oid += 1
    fills = pd.DataFrame(rows, columns=["order_id", "symbol", "window", "side", "strategy", "arrival_time",
                                        "arrival_mid", "time", "price", "qty", "mid_at_fill", "liquidity"])
    orders = fills.groupby("order_id")[["symbol", "window", "side", "strategy"]].first().join(implementation_shortfall(fills))
    orders["block"] = orders["symbol"] + "_" + orders["window"].astype(str)
    pas = fills.assign(p=(fills.liquidity == "passive") * fills.qty).groupby("order_id")["p"].sum()
    orders["passive_share"] = pas / orders["qty"]
    return fills, orders


# ---------------- 1. tune thresholds on 11:00-12:45 (out-of-sample forecasts)
tune_strats = {**{f"timing_{th}": ("signal_timing", {"theta": th}, "model") for th in GRID},
               **{f"pa_{k}": ("signal_passive", {"kappa": k}, "model") for k in GRID},
               "twap": ("twap", {}, None), "twap_passive": ("twap_passive", {}, None)}
_, tune_orders = simulate(tune_strats, TUNE)
tune_is = tune_orders.groupby("strategy")["is_bps"].mean()
theta = min(GRID, key=lambda th: tune_is[f"timing_{th}"])
kappa = min(GRID, key=lambda k: tune_is[f"pa_{k}"])
print("tuning IS:", tune_is.round(3).to_dict(), "chosen theta", theta, "kappa", kappa)

# ---------------- 2. evaluate on 12:45-15:55
STRATS = {
    "Sweep at arrival": ("sweep", {}, None),
    "TWAP, aggressive": ("twap", {}, None),
    "Almgren-Chriss, kT=1": ("ac", {"kT": 1.0}, None),
    "Almgren-Chriss, kT=2": ("ac", {"kT": 2.0}, None),
    "Almgren-Chriss, kT=3": ("ac", {"kT": 3.0}, None),
    "Almgren-Chriss, kT=5": ("ac", {"kT": 5.0}, None),
    "TWAP, passive with fallback": ("twap_passive", {}, None),
    "Signal timing": ("signal_timing", {"theta": theta}, "model"),
    "Signal passive/aggressive": ("signal_passive", {"kappa": kappa}, "model"),
    "Signal timing + passive/aggressive": ("signal_combined", {"theta": theta, "kappa": kappa}, "model"),
    "Oracle passive/aggressive": ("signal_passive", {"kappa": kappa}, "oracle"),
    "Oracle timing + passive/aggressive": ("signal_combined", {"theta": theta, "kappa": kappa}, "oracle"),
    **{f"sens: timing theta={th}": ("signal_timing", {"theta": th}, "model") for th in GRID},
    **{f"sens: passive/aggressive kappa={k}": ("signal_passive", {"kappa": k}, "model") for k in GRID},
}
fills, orders = simulate(STRATS, TEST)
fills[~fills.strategy.str.startswith("sens")].to_csv(f"{OUT}/sim_fills.csv", index=False)
orders.to_csv(f"{OUT}/sim_orders.csv")

key = ["symbol", "window", "side"]
ref = {r: orders[orders.strategy == r].set_index(key)["is_bps"] for r in ("TWAP, aggressive", "TWAP, passive with fallback")}
summary = {}
for name in STRATS:
    o = orders[orders.strategy == name]; oi = o.set_index(key)["is_bps"]
    mean, lo, hi = block_bootstrap_mean(o["is_bps"], o["block"])
    rec = {"is_mean": mean, "is_ci": [lo, hi], "is_sd": float(o["is_bps"].std()),
           "exec_bps": float(o["exec_bps"].mean()), "timing_bps": float(o["timing_bps"].mean()),
           "passive_share": float(o["passive_share"].mean()),
           "by_symbol": o.groupby("symbol")["is_bps"].mean().round(3).to_dict()}
    for r, label in (("TWAP, aggressive", "vs_twap"), ("TWAP, passive with fallback", "vs_passive")):
        d = (oi - ref[r].loc[oi.index]).values
        m, dlo, dhi = block_bootstrap_mean(d, o["block"].values)
        rec[label] = [m, dlo, dhi]
    summary[name] = rec
json.dump({"meta": meta, "theta": theta, "kappa": kappa, "tuning_is": tune_is.to_dict(),
           "n_orders_per_strategy": int(len(ref["TWAP, aggressive"])), "summary": summary},
          open(f"{OUT}/execution_summary.json", "w"), indent=2)
for k, v in summary.items():
    print(f"{k:40s} IS {v['is_mean']:6.2f} sd {v['is_sd']:5.2f} exec {v['exec_bps']:5.2f} timing {v['timing_bps']:5.2f} "
          f"pass {v['passive_share']:.2f} vsTWAP {v['vs_twap'][0]:6.3f} [{v['vs_twap'][1]:.3f},{v['vs_twap'][2]:.3f}] "
          f"vsPass {v['vs_passive'][0]:6.3f} [{v['vs_passive'][1]:.3f},{v['vs_passive'][2]:.3f}]")
print(meta)

# ---------------- figures
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ac = ["TWAP, aggressive", "Almgren-Chriss, kT=1", "Almgren-Chriss, kT=2", "Almgren-Chriss, kT=3",
      "Almgren-Chriss, kT=5", "Sweep at arrival"]
lab = ["TWAP (kT=0)", "kT=1", "kT=2", "kT=3", "kT=5", "sweep"]
axs[0].plot([summary[a]["is_sd"] for a in ac], [summary[a]["is_mean"] for a in ac], "o-")
for a, l in zip(ac, lab):
    off = (-10, -14) if l.startswith("TWAP") else (5, 5)
    axs[0].annotate(l, (summary[a]["is_sd"], summary[a]["is_mean"]), textcoords="offset points", xytext=off, fontsize=8)
axs[0].set_xlabel("risk: s.d. of implementation shortfall (bps)"); axs[0].set_ylabel("mean implementation shortfall (bps)")
axs[0].set_title("Almgren-Chriss cost-risk frontier (replay)"); axs[0].grid(alpha=.3)
show = ["TWAP, passive with fallback", "Signal timing", "Signal passive/aggressive", "Signal timing + passive/aggressive", "Oracle passive/aggressive"]
m = [summary[s]["vs_twap"][0] for s in show]
err = np.array([[summary[s]["vs_twap"][0] - summary[s]["vs_twap"][1] for s in show],
                [summary[s]["vs_twap"][2] - summary[s]["vs_twap"][0] for s in show]])
axs[1].barh(range(len(show)), m, xerr=err, color=["#7f7f7f", "#1f77b4", "#2ca02c", "#9467bd", "#d9d9d9"], capsize=3)
axs[1].set_yticks(range(len(show))); axs[1].set_yticklabels(show, fontsize=8); axs[1].axvline(0, color="k", lw=.6)
axs[1].set_xlabel("change in implementation shortfall vs aggressive TWAP (bps)")
axs[1].set_title("Saving per order, 95% block-bootstrap CI"); axs[1].grid(axis="x", alpha=.3)
fig.tight_layout(); fig.savefig(f"{OUT}/fig19_execution.png", dpi=140); plt.close(fig)
