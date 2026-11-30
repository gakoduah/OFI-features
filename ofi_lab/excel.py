"""Excel export of a TCA run.

The workbook is meant for colleagues who work in spreadsheets. The order-level sheet
holds the data; the Summary sheet recomputes every statistic with live Excel formulas
(COUNTIF, SUMIF, AVERAGEIF, SUMPRODUCT) from that sheet, so a user can filter, edit or
extend the orders and the summary updates itself. scripts/check_tooling.py recalculates
the workbook in LibreOffice and confirms the formulas reproduce the SQL results."""
from __future__ import annotations
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HEAD_FILL = PatternFill("solid", fgColor="1F3864")
HEAD_FONT = Font(bold=True, color="FFFFFF")
BPS, MONEY, PCT, INT = "0.00", "#,##0", "0.0%", "#,##0"


def _header(ws, cols, row=1):
    for j, c in enumerate(cols, 1):
        cell = ws.cell(row=row, column=j, value=c)
        cell.fill, cell.font = HEAD_FILL, HEAD_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = 30


def _widths(ws, widths):
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w


def export(path: str, orders: pd.DataFrame, by_symbol: pd.DataFrame, trade_date: str,
           group_label: str = "group", title: str = "TCA report") -> None:
    """orders: one row per parent order with columns order_id, symbol, side, grp, qty,
    notional, exec_bps, timing_bps, passive_share (as returned by ofi_lab.store.orders)."""
    wb = Workbook()

    # ---- Orders (data)
    ws = wb.active; ws.title = "Orders"
    cols = ["order_id", "symbol", "side", group_label, "qty", "notional ($)",
            "execution (bps)", "timing (bps)", "IS (bps)", "passive share"]
    _header(ws, cols)
    n = len(orders)
    for i, r in enumerate(orders.itertuples(index=False), start=2):
        ws.cell(i, 1, str(r.order_id)); ws.cell(i, 2, r.symbol); ws.cell(i, 3, int(r.side))
        ws.cell(i, 4, r.grp if r.grp is not None else r.symbol)
        ws.cell(i, 5, float(r.qty)).number_format = INT
        ws.cell(i, 6, float(r.notional)).number_format = MONEY
        ws.cell(i, 7, float(r.exec_bps)).number_format = BPS
        ws.cell(i, 8, float(r.timing_bps)).number_format = BPS
        ws.cell(i, 9, f"=G{i}+H{i}").number_format = BPS            # IS = execution + timing
        ws.cell(i, 10, float(r.passive_share)).number_format = PCT
    ws.freeze_panes = "A2"; ws.auto_filter.ref = f"A1:J{n + 1}"
    _widths(ws, [12, 9, 6, 34, 10, 16, 13, 12, 10, 11])

    # ---- Summary (live formulas over the Orders sheet)
    ss = wb.create_sheet("Summary", 0)
    ss["A1"] = title; ss["A1"].font = Font(bold=True, size=14)
    ss["A2"] = (f"Trade date {trade_date}. Every figure below is an Excel formula over the Orders sheet. "
                "IS = implementation shortfall vs. arrival mid, in bps; positive values are costs.")
    ss["A2"].font = Font(italic=True, color="555555")
    ss.merge_cells("A2:H2"); ss["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ss.row_dimensions[2].height = 32
    hdr = [group_label, "orders", "notional ($)", "IS, notional-weighted (bps)", "IS, mean (bps)",
           "execution, notional-weighted (bps)", "timing, notional-weighted (bps)", "passive share"]
    _header(ss, hdr, row=4)
    ss.row_dimensions[4].height = 48
    g = orders.assign(key=orders.grp.where(orders.grp.notna(), orders.symbol),
                      w=orders.notional * (orders.exec_bps + orders.timing_bps))
    g = g.groupby("key", sort=False)[["w", "notional"]].sum()
    keys = list((g.w / g.notional).sort_values(kind="stable").index)   # cheapest first, as in SQL
    rng = lambda col: f"Orders!${col}$2:${col}${n + 1}"
    for k, key in enumerate(keys):
        r = 5 + k
        ss.cell(r, 1, key)
        ss.cell(r, 2, f"=COUNTIF({rng('D')},A{r})").number_format = INT
        ss.cell(r, 3, f"=SUMIF({rng('D')},A{r},{rng('F')})").number_format = MONEY
        ss.cell(r, 4, f"=SUMPRODUCT(({rng('D')}=A{r})*{rng('F')}*{rng('I')})/C{r}").number_format = BPS
        ss.cell(r, 5, f"=AVERAGEIF({rng('D')},A{r},{rng('I')})").number_format = BPS
        ss.cell(r, 6, f"=SUMPRODUCT(({rng('D')}=A{r})*{rng('F')}*{rng('G')})/C{r}").number_format = BPS
        ss.cell(r, 7, f"=SUMPRODUCT(({rng('D')}=A{r})*{rng('F')}*{rng('H')})/C{r}").number_format = BPS
        ss.cell(r, 8, f"=AVERAGEIF({rng('D')},A{r},{rng('J')})").number_format = PCT
    t = 5 + len(keys)
    ss.cell(t, 1, "All orders").font = Font(bold=True)
    ss.cell(t, 2, f"=SUM(B5:B{t - 1})").number_format = INT
    ss.cell(t, 3, f"=SUM(C5:C{t - 1})").number_format = MONEY
    ss.cell(t, 4, f"=SUMPRODUCT({rng('F')},{rng('I')})/C{t}").number_format = BPS
    ss.cell(t, 5, f"=AVERAGE({rng('I')})").number_format = BPS
    ss.cell(t, 6, f"=SUMPRODUCT({rng('F')},{rng('G')})/C{t}").number_format = BPS
    ss.cell(t, 7, f"=SUMPRODUCT({rng('F')},{rng('H')})/C{t}").number_format = BPS
    ss.cell(t, 8, f"=AVERAGE({rng('J')})").number_format = PCT
    for j in range(1, 9): ss.cell(t, j).font = Font(bold=True)
    ss.freeze_panes = "B5"
    _widths(ss, [36, 9, 16, 15, 12, 17, 15, 11])
    ss.page_setup.orientation = "landscape"; ss.page_setup.fitToWidth = 1; ss.page_setup.fitToHeight = 0
    ss.sheet_properties.pageSetUpPr.fitToPage = True
    ss.print_area = f"A1:H{t}"

    # ---- By symbol (values from the SQL summary)
    sy = wb.create_sheet("By symbol", 1)
    bcols = ["symbol", "orders", "notional ($)", "IS, notional-weighted (bps)", "IS, mean (bps)",
             "execution (bps)", "timing (bps)", "passive share"]
    _header(sy, bcols)
    for i, r in enumerate(by_symbol.itertuples(index=False), start=2):
        vals = [r.key, int(r.orders), float(r.notional), float(r.is_notional_wtd_bps), float(r.is_mean_bps),
                float(r.exec_bps), float(r.timing_bps), float(r.passive_share)]
        fmts = [None, INT, MONEY, BPS, BPS, BPS, BPS, PCT]
        for j, (v, f) in enumerate(zip(vals, fmts), 1):
            c = sy.cell(i, j, v)
            if f: c.number_format = f
    sy.freeze_panes = "A2"; _widths(sy, [10, 9, 16, 15, 12, 13, 12, 11])

    # ---- Exceptions
    ex = wb.create_sheet("Exceptions", 2)
    worst = orders.assign(is_bps=orders.exec_bps + orders.timing_bps).sort_values("is_bps", ascending=False).head(10)
    _header(ex, ["order_id", "symbol", group_label, "side", "qty", "IS (bps)", "execution (bps)", "timing (bps)"])
    for i, r in enumerate(worst.itertuples(index=False), start=2):
        for j, (v, f) in enumerate(zip([str(r.order_id), r.symbol, r.grp, int(r.side), float(r.qty),
                                        float(r.is_bps), float(r.exec_bps), float(r.timing_bps)],
                                       [None, None, None, None, INT, BPS, BPS, BPS]), 1):
            c = ex.cell(i, j, v)
            if f: c.number_format = f
    _widths(ex, [12, 9, 34, 6, 10, 10, 13, 12])

    # ---- Notes
    nt = wb.create_sheet("Notes")
    notes = [("Trade date", trade_date),
             ("Implementation shortfall", "side x (fill price - arrival mid) / arrival mid, in bps, quantity-weighted per order"),
             ("Execution component", "fill price vs. mid at the time of the fill: spread paid or earned, book walking"),
             ("Timing component", "mid at the fill vs. arrival mid: drift and adverse selection"),
             ("Notional-weighted", "orders weighted by traded notional; 'mean' weights every order equally"),
             ("Source", "ofi_lab.report (github.com/gakoduah/OFI-features); order table computed in SQL")]
    for i, (k, v) in enumerate(notes, start=1):
        nt.cell(i, 1, k).font = Font(bold=True); nt.cell(i, 2, v)
    _widths(nt, [26, 100])
    wb.save(path)
