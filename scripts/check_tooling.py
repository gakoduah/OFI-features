"""End-to-end check of the TCA tooling on the replay fills. It checks the files the
pipeline delivers (outputs/tca.sqlite and outputs/tca_report.xlsx, written by
`python -m ofi_lab.report ... --db --xlsx`, and built here if missing): the SQL order table
must match the Python implementation shortfall, the workbook's formulas (recalculated in
LibreOffice when available) must match SQL, and the JSON API must return the same summary.
Writes outputs/tooling_check.json. Run after execution_study.py."""
import sys, os, json, shutil, subprocess, tempfile, threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from openpyxl import load_workbook
from ofi_lab import store, api
from ofi_lab.tca import implementation_shortfall

DATE, OUT = "2012-06-21", "outputs"
TITLE = "Execution replay, 12:45-15:55, 21 June 2012"
db, xlsx = f"{OUT}/tca.sqlite", f"{OUT}/tca_report.xlsx"
f = pd.read_csv(f"{OUT}/sim_fills.csv")
res = {"fills": int(len(f)), "orders": int(f.order_id.nunique())}
if not (os.path.exists(db) and os.path.exists(xlsx)):
    subprocess.run([sys.executable, "-m", "ofi_lab.report", "--fills", f"{OUT}/sim_fills.csv",
                    "--out", f"{OUT}/tca_report.html", "--group", "strategy", "--title", TITLE,
                    "--db", db, "--date", DATE, "--xlsx", xlsx], check=True)

# 1. SQL store vs Python
con = store.connect(db)
o = store.orders(con, DATE).set_index("order_id")
ref = implementation_shortfall(f)
res["sql_vs_python_max_abs_diff_bps"] = float(np.max(np.abs(o.loc[ref.index.astype(str), "is_bps"].values - ref["is_bps"].values)))
summ = store.summary(con, DATE, "grp").set_index("key")

# 2. Excel workbook; formulas recalculated by LibreOffice
if shutil.which("soffice"):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["soffice", "--headless", "--convert-to", "xlsx", "--outdir", tmp, xlsx],
                       check=True, capture_output=True, timeout=300)
        ws = load_workbook(os.path.join(tmp, os.path.basename(xlsx)), data_only=True)["Summary"]
        diffs, r = [], 5
        while ws.cell(r, 1).value not in (None, "All orders"):
            k = ws.cell(r, 1).value
            diffs += [abs(ws.cell(r, 4).value - summ.loc[k, "is_notional_wtd_bps"]),
                      abs(ws.cell(r, 6).value - summ.loc[k, "exec_bps"]),
                      abs(ws.cell(r, 7).value - summ.loc[k, "timing_bps"]),
                      abs(ws.cell(r, 2).value - summ.loc[k, "orders"])]
            r += 1
        res["excel_formulas_vs_sql_max_abs_diff"] = float(max(diffs))
        res["excel_rows_checked"] = r - 5
else:
    res["excel_formulas_vs_sql_max_abs_diff"] = None

# 3. JSON API round trip
httpd = api.serve("127.0.0.1", 0)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{httpd.server_address[1]}"
out = api.request_tca(url, f, group="strategy", trade_date=DATE)
httpd.shutdown()
res["api_orders"] = out["orders"]
res["api_vs_sql_max_abs_diff_bps"] = float(max(abs(row["is_notional_wtd_bps"] - summ.loc[row["key"], "is_notional_wtd_bps"])
                                               for row in out["summary"]))
json.dump(res, open(f"{OUT}/tooling_check.json", "w"), indent=2)
print(json.dumps(res, indent=2))
