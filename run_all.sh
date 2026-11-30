#!/usr/bin/env bash
# Reproduce every number and figure in the report from the raw LOBSTER sample files.
# Usage: place the ten LOBSTER *_message_10.csv / *_orderbook_10.csv files in xi_data/, then
#        bash run_all.sh
set -euo pipefail
PY=${PYTHON:-python3}
mkdir -p outputs data
cp xi_data/AAPL_*_message_10.csv data/msg.csv
cp xi_data/AAPL_*_orderbook_10.csv data/book.csv

$PY -m pytest -q tests/                                 # unit tests first

$PY scripts/ofi_analysis.py data                        # Sections 4-6: single-asset OFI
$PY scripts/ofi_extensions.py data > outputs/ext.json   # linearity, persistence, intraday, horizons
$PY scripts/xi_analysis.py xi_data                      # cross-impact
$PY scripts/ofi_rigor.py xi_data > outputs/rigor.json   # structural test, Wald, Clark-West
$PY scripts/structural_stats.py xi_data > /dev/null     # significance of the depth law
$PY scripts/ofi_advanced.py xi_data > outputs/adv.json  # lead-lag, spectrum, strategy test
$PY scripts/tca_analysis.py xi_data > /dev/null         # Section 7: audit, TCA, pre-trade
$PY scripts/robust.py xi_data > /dev/null               # HAC robustness, depth-scaled models
$PY scripts/signal_study.py xi_data                     # Section 8: forecasting
$PY scripts/execution_study.py xi_data                  # Section 9: execution replay
$PY -m ofi_lab.report --fills outputs/sim_fills.csv --out outputs/tca_report.html \
    --group strategy --title "Execution replay, 12:45-15:55, 21 June 2012" \
    --db outputs/tca.sqlite --date 2012-06-21 --xlsx outputs/tca_report.xlsx   # Section 10
$PY scripts/check_tooling.py > /dev/null   # SQL vs Python, Excel vs SQL, API round trip
echo "All results written to outputs/"
