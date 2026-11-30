# From Order Flow to Execution Cost

Research and tooling on real NASDAQ limit-order-book data (LOBSTER sample, 21 June 2012:
AAPL, AMZN, GOOG, INTC, MSFT; 2.1 million events, ten levels per side).

The project goes from **price formation** to **trading decisions**:

| Question | Main result |
|---|---|
| How much does order flow imbalance (OFI) explain? | One integrated OFI factor explains 48.5% of one-second AAPL price changes |
| Is impact structured? | Linear, permanent, and scales with 1/depth, as a model proved in the report predicts (r = 0.67, p = 0.011) |
| Does OFI predict returns? | Own OFI barely (R² ≈ 0.7%); cross-asset OFI adds a small, highly significant edge (HAC Clark–West 4.5–7.3) |
| Is that edge tradeable? | No: break-even cost 0.07–0.12 bps per unit vs effective half-spreads of 0.77–2.02 bps |
| What does trading cost? | Effective spread decomposed into realized spread and impact for 124k executions; liquidity providers in one-tick stocks lose about 1 bp to adverse selection |
| Can a richer model forecast? | Walk-forward gradient boosting: one-second R² 1.3–3.9%, 81–82% directional accuracy in one-tick stocks (queue-imbalance driven) |
| Does the forecast lower execution cost? | In a replay of 380 paired orders per strategy, a rest-or-cross policy saves 0.29 bps vs aggressive TWAP and 0.10 bps vs passive TWAP (both significant), about 12% of the gain the same policy would achieve with perfect foresight |
| Can a desk use the cost numbers? | Post-trade TCA tooling computes implementation shortfall once and delivers it as an HTML report, a SQLite database (cost computed in SQL), an Excel workbook with live formulas, and a JSON web API; all four agree to within 1e-14 bps on 122,023 fills |

The full write-up, with proofs, is in [`report/From_Order_Flow_to_Execution_Cost.pdf`](report/From_Order_Flow_to_Execution_Cost.pdf).

## Repository layout

```
ofi_lab/                 reusable package
  data.py                LOBSTER loading and data-quality audit
  features.py            OFI (Cont-Kukanov-Stoikov), causal 1-second feature grid
  stats.py               OLS, Newey-West, Clark-West, block bootstrap
  tca.py                 spread decomposition, implementation shortfall
  signals.py             walk-forward forecasting (OLS / ridge / gradient boosting)
  execution.py           order-book replay simulator, TWAP / Almgren-Chriss / signal policies
  report.py              post-trade TCA report generator (HTML; optional SQLite and Excel output)
  store.py               SQLite fills store; implementation shortfall computed in SQL
  excel.py               Excel workbook whose summary is live formulas over the order sheet
  api.py                 JSON web API (standard library only) and a one-call client
tests/                   23 unit tests (pytest)
scripts/                 one script per section of the report (run in order by run_all.sh)
  ofi_analysis.py        contemporaneous impact, multi-level and integrated OFI
  ofi_extensions.py      linearity, persistence, intraday impact, prediction horizons
  xi_analysis.py         cross-impact across five stocks
  ofi_rigor.py           structural depth test, HAC Wald, Clark-West
  structural_stats.py    significance of the depth law
  ofi_advanced.py        lead-lag, market mode, cost-aware strategy test
  tca_analysis.py        data audit, post-trade TCA, pre-trade impact models
  robust.py              HAC robustness, depth-scaled impact models
  signal_study.py        walk-forward forecasting study
  execution_study.py     execution replay study
  check_tooling.py       confirms Python, SQL, Excel and API results agree
run_all.sh               regenerates every number and figure (about 3 minutes)
report/                  LaTeX source, figures and PDF
  samples/               the HTML report and Excel workbook produced from the replay fills
```

## Quick start

```bash
pip install -r requirements.txt
# download the five LOBSTER level-10 sample files (lobsterdata.com) into xi_data/
bash run_all.sh            # tests + full pipeline, about 3 minutes; outputs/ holds JSON + figures
```

Each script writes its numbers to `outputs/*.json`; a clean rerun reproduces them bit for bit.
LibreOffice (`soffice`) is optional: when present, the Excel formulas are recalculated and
checked against SQL; otherwise that one check is skipped.

## Post-trade TCA tooling

```bash
# HTML report, plus a SQLite store and an Excel workbook
python -m ofi_lab.report --fills fills.csv --out tca_report.html --group strategy \
    --db tca.sqlite --date 2012-06-21 --xlsx tca_report.xlsx

# JSON web API
python -m ofi_lab.api --port 8080
curl -s localhost:8080/health
```

```python
from ofi_lab import api, store
out = api.request_tca("http://localhost:8080", fills_df, group="strategy")   # POST /tca/summary
con = store.connect("tca.sqlite")
store.summary(con, "2012-06-21", by="symbol")                               # SQL aggregation
```

Required columns: `order_id, symbol, side (+1/-1), arrival_mid, price, qty, mid_at_fill`
(optional: `liquidity`, any grouping column). The input is validated before anything is
built, and the database schema enforces the same rules with `CHECK` constraints.

- **HTML report:** implementation shortfall (notional- and equal-weighted, percentiles), its
  split into execution and timing cost, passive share, results by group and symbol, and the
  most expensive orders.
- **SQLite store:** one table of fills indexed by trade date and order; reloading a date
  replaces it, so history accumulates across days. Order-level and grouped IS are SQL
  queries (`ORDERS_SQL`, `SUMMARY_SQL` in `store.py`).
- **Excel workbook:** Summary, By symbol, Exceptions, Orders and Notes sheets. Every summary
  statistic is a formula (`COUNTIF`, `SUMIF`, `AVERAGEIF`, `SUMPRODUCT`) over the Orders
  sheet, so editing or filtering orders updates the summary.
- **JSON API:** `GET /health`, `POST /tca/summary`, `POST /tca/orders`; bad input returns
  400 with a reason, oversized bodies 413.

`scripts/check_tooling.py` runs all four on the replay fills: SQL vs Python differ by at most
1.1e-14 bps, the LibreOffice-recalculated Excel formulas vs SQL by 4.7e-15, and the API
returns the SQL figures exactly.

## Execution simulator in brief

Marketable child orders walk the recorded book. Passive orders join the back of the queue
and fill only after the queue ahead of them has traded (cancellations ahead are ignored,
which is conservative) or on a trade-through. Every start time has one buy and one sell, so
market drift cancels from strategy comparisons. Thresholds are tuned on 11:00–12:45 and
evaluated on 12:45–15:55 with walk-forward forecasts.

## Limitations

One trading day; NASDAQ only; visible book only; the replay does not let our orders alter
the recorded book (permanent impact does not affect schedule comparisons, as shown in the
report, but book resilience is not modelled). See the report's discussion section.

## How this was built

The code was written with the help of AI coding assistants. The results rest on what can be
checked independently: unit tests against hand-computed cases, run-time assertions in the
simulator, agreement between the Python, SQL, Excel and API implementations of the cost
calculation, a bit-identical rerun of the whole pipeline from a clean copy, and a cross-check
of every number in the report against the JSON outputs.

## Data

LOBSTER sample files (Huang & Polak, lobsterdata.com) are not redistributed here.
