"""SQL store, Excel export and JSON API must reproduce the Python TCA exactly."""
import json, shutil, subprocess, threading, urllib.error, urllib.request
import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from ofi_lab import store, excel, api
from ofi_lab.tca import implementation_shortfall


def fills(n_orders=40, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for o in range(n_orders):
        side = rng.choice([-1, 1]); m0 = 50 + rng.normal(0, 5); sym = ["A", "B", "C"][o % 3]
        for k in range(rng.integers(1, 6)):
            mid = m0 * (1 + rng.normal(0, 4e-4))
            rows.append((o, sym, side, m0, mid + side * abs(rng.normal(0.01, 0.005)), float(rng.integers(1, 9) * 100), mid,
                         rng.choice(["passive", "aggressive"]), ["twap", "pov"][o % 2]))
    return pd.DataFrame(rows, columns=["order_id", "symbol", "side", "arrival_mid", "price", "qty", "mid_at_fill",
                                       "liquidity", "strategy"])


def test_sql_matches_python():
    f = fills(); con = store.connect()
    assert store.ingest(con, f, "2024-01-02", "strategy") == len(f)
    o = store.orders(con, "2024-01-02").set_index("order_id")
    ref = implementation_shortfall(f)
    for c in ("exec_bps", "timing_bps", "is_bps"):
        assert np.allclose(o.loc[ref.index.astype(str), c].values, ref[c].values, atol=1e-9)
    s = store.summary(con, "2024-01-02", "grp").set_index("key")
    o2 = o.reset_index()
    for g, d in o2.groupby("grp"):
        assert s.loc[g, "orders"] == len(d)
        assert s.loc[g, "is_notional_wtd_bps"] == pytest.approx(np.average(d.is_bps, weights=d.notional))


def test_reload_same_date_replaces_and_dates_accumulate():
    f = fills(); con = store.connect()
    store.ingest(con, f, "d1"); store.ingest(con, f, "d1"); store.ingest(con, f.head(5), "d2")
    assert con.execute("SELECT COUNT(*) FROM fills WHERE trade_date='d1'").fetchone()[0] == len(f)
    assert store.dates(con) == ["d1", "d2"]


def test_schema_rejects_bad_rows():
    con = store.connect(); bad = fills().head(3).copy(); bad.loc[0, "side"] = 0
    with pytest.raises(Exception):
        store.ingest(con, bad, "d")


def test_excel_export(tmp_path):
    f = fills(); con = store.connect(); store.ingest(con, f, "d", "strategy")
    p = tmp_path / "t.xlsx"
    excel.export(str(p), store.orders(con, "d"), store.summary(con, "d", "symbol"), "d", "strategy")
    wb = load_workbook(p)
    assert wb.sheetnames == ["Summary", "By symbol", "Exceptions", "Orders", "Notes"]
    assert str(wb["Summary"]["D5"].value).startswith("=SUMPRODUCT(")
    assert wb["Orders"]["I2"].value == "=G2+H2"


@pytest.mark.skipif(shutil.which("soffice") is None, reason="LibreOffice not installed")
def test_excel_formulas_recalculate_to_sql_values(tmp_path):
    f = fills(); con = store.connect(); store.ingest(con, f, "d", "strategy")
    p = tmp_path / "t.xlsx"
    excel.export(str(p), store.orders(con, "d"), store.summary(con, "d", "symbol"), "d", "strategy")
    out = tmp_path / "calc"
    subprocess.run(["soffice", "--headless", "--convert-to", "xlsx", "--outdir", str(out), str(p)],
                   check=True, capture_output=True, timeout=180)
    ws = load_workbook(out / "t.xlsx", data_only=True)["Summary"]
    sql = store.summary(con, "d", "grp").set_index("key")
    for r in range(5, 7):
        k = ws.cell(r, 1).value
        assert ws.cell(r, 2).value == sql.loc[k, "orders"]
        assert ws.cell(r, 4).value == pytest.approx(sql.loc[k, "is_notional_wtd_bps"], abs=1e-9)
        assert ws.cell(r, 7).value == pytest.approx(sql.loc[k, "timing_bps"], abs=1e-9)


@pytest.fixture
def server():
    httpd = api.serve("127.0.0.1", 0)
    th = threading.Thread(target=httpd.serve_forever, daemon=True); th.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_api_health_summary_and_errors(server):
    assert json.loads(urllib.request.urlopen(server + "/health").read())["status"] == "ok"
    f = fills()
    out = api.request_tca(server, f, group="strategy", trade_date="2024-01-02")
    assert out["orders"] == f.order_id.nunique()
    con = store.connect(); store.ingest(con, f, "x", "strategy")
    ref = store.summary(con, "x", "grp").set_index("key")
    for row in out["summary"]:
        assert row["is_notional_wtd_bps"] == pytest.approx(ref.loc[row["key"], "is_notional_wtd_bps"])
    orders = api.request_tca(server, f, endpoint="orders")["orders"]
    assert len(orders) == f.order_id.nunique()
    with pytest.raises(urllib.error.HTTPError) as e:
        api.request_tca(server, f.drop(columns="price"))
    assert e.value.code == 400
