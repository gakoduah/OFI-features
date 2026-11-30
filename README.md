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
  report.py              post-trade TCA report generator (HTML)
tests/                   17 unit tests (pytest)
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
run_all.sh               regenerates every number and figure (about 3 minutes)
report/                  LaTeX source, figures and PDF
```

## Quick start

```bash
pip install -r requirements.txt
# download the five LOBSTER level-10 sample files (lobsterdata.com) into xi_data/
bash run_all.sh            # tests + full pipeline, about 3 minutes; outputs/ holds JSON + figures
```

Each script writes its numbers to `outputs/*.json`; a clean rerun reproduces them bit for bit.

## TCA report tool

```bash
python -m ofi_lab.report --fills fills.csv --out tca_report.html --group strategy
```

Required columns: `order_id, symbol, side (+1/-1), arrival_mid, price, qty, mid_at_fill`
(optional: `liquidity`, any grouping column). The input is validated before the report is
built. The report shows implementation shortfall (notional- and equal-weighted, percentiles),
its split into execution and timing cost, passive share, results by group and symbol, and
the most expensive orders.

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
simulator, a bit-identical rerun of the whole pipeline from a clean copy, and a cross-check of
every number in the report against the JSON outputs.

## Data

LOBSTER sample files (Huang & Polak, lobsterdata.com) are not redistributed here.
