"""Post-trade TCA report: turns a fills file into a self-contained HTML report, and
optionally stores the fills in a SQLite database and exports an Excel workbook.

Usage:
    python -m ofi_lab.report --fills fills.csv --out tca_report.html [--group strategy]
                             [--db tca.sqlite --date 2012-06-21] [--xlsx tca_report.xlsx]

Required columns: order_id, symbol, side (+1 buy / -1 sell), arrival_mid, price, qty,
mid_at_fill. Optional: liquidity ("passive"/"aggressive"), any grouping column
(e.g. strategy, trader, algo)."""
from __future__ import annotations
import argparse, base64, io, html
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from .tca import implementation_shortfall

REQUIRED = ["order_id", "symbol", "side", "arrival_mid", "price", "qty", "mid_at_fill"]


def validate(f: pd.DataFrame) -> list[str]:
    """Return a list of data problems (empty when the file is clean)."""
    issues = [f"missing column: {c}" for c in REQUIRED if c not in f.columns]
    if issues: return issues
    if f[REQUIRED].isna().any().any(): issues.append("missing values in required columns")
    if not f["side"].isin([1, -1]).all(): issues.append("side must be +1 or -1")
    if (f["qty"] <= 0).any(): issues.append("non-positive fill quantities")
    if (f["price"] <= 0).any() or (f["arrival_mid"] <= 0).any(): issues.append("non-positive prices")
    far = (f["price"] / f["arrival_mid"] - 1).abs() > 0.05
    if far.any(): issues.append(f"{int(far.sum())} fills more than 5% from arrival mid (check units)")
    if f.groupby("order_id")["side"].nunique().gt(1).any(): issues.append("orders with mixed sides")
    return issues


def order_table(fills: pd.DataFrame, group: str | None) -> pd.DataFrame:
    keep = ["symbol", "side", "arrival_mid"] + ([group] if group else [])
    o = fills.groupby("order_id")[keep].first().join(implementation_shortfall(fills))
    o["notional"] = fills.assign(n=fills.price * fills.qty).groupby("order_id")["n"].sum()
    if "liquidity" in fills.columns:
        o["passive_share"] = fills.assign(p=(fills.liquidity == "passive") * fills.qty).groupby("order_id")["p"].sum() / o["qty"]
    return o


def summarize(o: pd.DataFrame, by: str) -> pd.DataFrame:
    g = o.groupby(by)
    w = lambda col: g.apply(lambda d: np.average(d[col], weights=d["notional"]), include_groups=False)
    s = pd.DataFrame({"orders": g.size(), "notional ($)": g["notional"].sum(),
                      "IS, notional-wtd (bps)": w("is_bps"), "IS mean (bps)": g["is_bps"].mean(),
                      "IS median": g["is_bps"].median(), "IS p90": g["is_bps"].quantile(0.9),
                      "IS s.d.": g["is_bps"].std(), "execution (bps)": w("exec_bps"), "timing (bps)": w("timing_bps")})
    if "passive_share" in o.columns: s["passive share"] = g["passive_share"].mean()
    return s


def _img(fig) -> str:
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110, bbox_inches="tight"); plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"/>'


def _fmt(df: pd.DataFrame) -> str:
    return df.to_html(float_format=lambda x: f"{round(x, 2) + 0.0:,.2f}", border=0, classes="t")   # + 0.0 avoids "-0.00"


def build(fills: pd.DataFrame, group: str | None = None, title: str = "Post-trade TCA report") -> str:
    issues = validate(fills)
    if issues: raise ValueError("; ".join(issues))
    o = order_table(fills, group)
    key = group or "symbol"
    s = summarize(o, key).sort_values("IS, notional-wtd (bps)")
    figs = []
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(s) + 1.2))
    groups = list(s.index)
    ax.boxplot([o.loc[o[key] == k, "is_bps"] for k in groups], orientation="horizontal", showfliers=False, tick_labels=groups)
    ax.axvline(0, color="gray", lw=.6); ax.set_xlabel("implementation shortfall (bps, + = cost)")
    ax.set_title("Distribution of implementation shortfall by " + key); figs.append(_img(fig))
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(s) + 1.2))
    y = np.arange(len(s))
    ax.barh(y, s["execution (bps)"], label="execution (spread, book walking)")
    ax.barh(y, s["timing (bps)"], left=np.where(s["timing (bps)"] > 0, s["execution (bps)"], 0), label="timing (drift, adverse selection)")
    ax.scatter(s["IS, notional-wtd (bps)"], y, color="k", zorder=3, label="total")
    ax.set_yticks(y); ax.set_yticklabels(groups); ax.axvline(0, color="gray", lw=.6)
    ax.set_xlabel("bps (notional-weighted)"); ax.legend(fontsize=7); ax.set_title("Cost decomposition"); figs.append(_img(fig))
    worst = o.sort_values("is_bps", ascending=False).head(10)[[c for c in ["symbol", group, "side", "qty", "is_bps", "exec_bps", "timing_bps"] if c]]
    by_sym = summarize(o, "symbol")
    css = ("body{font-family:Helvetica,Arial,sans-serif;margin:28px;color:#222;max-width:1100px}"
           "h1{font-size:22px}h2{font-size:16px;margin-top:26px;border-bottom:1px solid #ddd}"
           ".t{border-collapse:collapse;font-size:12px}.t td,.t th{padding:4px 9px;text-align:right}"
           ".t tr:nth-child(even){background:#f6f6f6}.k{display:inline-block;margin-right:28px}"
           ".k b{display:block;font-size:20px}.note{font-size:12px;color:#555}")
    tot = o["notional"].sum()
    kpi = (f'<div class="k"><b>{len(o):,}</b>orders</div><div class="k"><b>${tot/1e6:,.1f}m</b>notional</div>'
           f'<div class="k"><b>{np.average(o.is_bps, weights=o.notional):.2f} bps</b>notional-weighted IS</div>'
           f'<div class="k"><b>{fills["symbol"].nunique()}</b>symbols</div>')
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>{css}</style></head><body><h1>{html.escape(title)}</h1>{kpi}
<p class="note">Implementation shortfall is measured against the arrival mid; positive values are costs.
It splits exactly into an execution component (fill price versus the mid at the time of the fill:
spread paid or earned and book walking) and a timing component (mid at the fill versus the arrival
mid: drift and adverse selection). Input passed {len(REQUIRED)} schema checks.</p>
<h2>Summary by {html.escape(key)}</h2>{_fmt(s)}{''.join(figs)}
<h2>Summary by symbol</h2>{_fmt(by_sym)}
<h2>Ten most expensive orders (exceptions)</h2>{_fmt(worst)}
</body></html>"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fills", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--group", default=None); ap.add_argument("--title", default="Post-trade TCA report")
    ap.add_argument("--db", default=None, help="SQLite file to store the fills in (one load per date)")
    ap.add_argument("--date", default="unspecified", help="trade date label used in the database")
    ap.add_argument("--xlsx", default=None, help="also write an Excel workbook")
    a = ap.parse_args(argv)
    f = pd.read_csv(a.fills)
    open(a.out, "w").write(build(f, a.group, a.title))
    print(f"wrote {a.out}")
    if a.db or a.xlsx:
        from . import store, excel
        con = store.connect(a.db or ":memory:")
        rows = store.ingest(con, f, a.date, a.group)
        if a.db: print(f"stored {rows} fills for {a.date} in {a.db}")
        if a.xlsx:
            excel.export(a.xlsx, store.orders(con, a.date), store.summary(con, a.date, "symbol"),
                         a.date, group_label=a.group or "symbol", title=a.title)
            print(f"wrote {a.xlsx}")


if __name__ == "__main__":
    main()
