"""Walk-forward evaluation of short-horizon signals and the morning-trained model used by
the execution study. Run: python3 scripts/signal_study.py xi_data"""
import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ofi_lab.signals import build_panel, walk_forward, metrics, fit_predict, models, TICKERS, SPLIT, _xy
from ofi_lab.features import target

D = sys.argv[1] if len(sys.argv) > 1 else "xi_data"
OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
grids, panel = build_panel(D)
for tk in TICKERS:
    grids[tk].to_pickle(f"{OUT}/grid_{tk}.pkl")
res = {"walk_forward": {}, "importance": {}, "exec_model": {}}

# ---- 1. walk-forward, horizons 1s and 10s
for h in (1, 10):
    res["walk_forward"][f"{h}s"] = {}
    for tk in TICKERS:
        wf = walk_forward(panel[tk], grids[tk], h)
        if h == 10:
            wf["All features (GBM)"].to_pickle(f"{OUT}/wf10_{tk}.pkl")   # out-of-sample, 11:00-16:00
        res["walk_forward"][f"{h}s"][tk] = {k: metrics(wf["y"], wf[k]) for k in models()}
        res["walk_forward"][f"{h}s"][tk]["n_test"] = int(len(wf))
        print(h, tk, {k: round(v["oos_r2"], 4) for k, v in res["walk_forward"][f"{h}s"][tk].items() if isinstance(v, dict)})

# ---- 2. morning-trained 10s model: afternoon predictions for the execution study,
#         and grouped permutation importance on the afternoon
def groups_for(cols):
    return {"queue/depth imbalance": ["qi", "di5"],
            "own order flow": [c for c in cols if c.startswith(("ofi", "flow"))],
            "cross-asset": [c for c in cols if c.startswith("x_")],
            "returns & volatility": ["ret1", "ret5", "ret30", "vol30"],
            "spread, depth, time": ["spread_ticks", "spread_bps", "log_depth", "tod"]}
rng = np.random.default_rng(0)
for tk in TICKERS:
    F = panel[tk]; y = target(grids[tk], 10)
    X, Y = _xy(F, y, list(F.columns))
    tr = X.index <= SPLIT - 11; te = X.index >= SPLIT
    pred, mdl, cols = fit_predict("All features (GBM)", X[tr], Y[tr], X[te])
    # predictions for every afternoon second (features exist even where the target does not)
    Fa = F[F.index >= SPLIT].replace([np.inf, -np.inf], np.nan)
    pa = pd.Series(mdl.predict(Fa[cols].values), index=Fa.index)
    pa.to_pickle(f"{OUT}/pred10_{tk}.pkl")
    res["exec_model"][tk] = metrics(Y[te], pred)
    base = np.mean((Y[te].values - pred) ** 2)
    imp = {}
    for gname, gcols in groups_for(cols).items():
        losses = []
        for _ in range(5):
            Xp = X[te].copy()
            perm = rng.permutation(len(Xp))
            Xp[gcols] = Xp[gcols].values[perm]
            losses.append(np.mean((Y[te].values - mdl.predict(Xp[cols].values)) ** 2))
        imp[gname] = float((np.mean(losses) - base) / np.sum((Y[te].values - Y[te].mean()) ** 2) * len(Y[te]))
    res["importance"][tk] = imp      # drop in OOS R^2 when the group is permuted
    print("exec", tk, res["exec_model"][tk], {k: round(v, 4) for k, v in imp.items()})

json.dump(res, open(f"{OUT}/signal_summary.json", "w"), indent=2)

# ---- figures
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
mk = list(models())
for ax, h in zip(axs, ("1s", "10s")):
    x = np.arange(len(TICKERS)); w = 0.27
    for k, key in enumerate(mk):
        ax.bar(x + (k - 1) * w, [res["walk_forward"][h][tk][key]["oos_r2"] for tk in TICKERS], w, label=key)
    ax.set_xticks(x); ax.set_xticklabels(TICKERS); ax.axhline(0, color="gray", lw=.6)
    ax.set_title(f"Walk-forward out-of-sample $R^2$, {h} horizon"); ax.grid(axis="y", alpha=.3)
axs[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/fig17_signal.png", dpi=140); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3.8))
gn = list(groups_for(panel['AAPL'].columns)); x = np.arange(len(gn)); w = 0.16
for k, tk in enumerate(TICKERS):
    ax.bar(x + (k - 2) * w, [res["importance"][tk][g] for g in gn], w, label=tk)
ax.set_xticks(x); ax.set_xticklabels(gn, fontsize=8); ax.set_ylabel("drop in OOS $R^2$ when permuted")
ax.set_title("What drives the 10s forecast (afternoon, model trained on morning)"); ax.legend(fontsize=7)
ax.grid(axis="y", alpha=.3); fig.tight_layout(); fig.savefig(f"{OUT}/fig18_importance.png", dpi=140); plt.close(fig)
