"""SQLite store for daily fills, with implementation shortfall computed in SQL.

A desk accumulates fills day after day; keeping them in a database lets the TCA be
recomputed for any date, strategy or symbol with a query. The SQL below reproduces
``ofi_lab.tca.implementation_shortfall`` exactly (tested to 1e-9)."""
from __future__ import annotations
import sqlite3
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS fills (
    trade_date   TEXT    NOT NULL,
    order_id     TEXT    NOT NULL,
    symbol       TEXT    NOT NULL,
    side         INTEGER NOT NULL CHECK (side IN (-1, 1)),
    grp          TEXT,
    arrival_mid  REAL    NOT NULL CHECK (arrival_mid > 0),
    price        REAL    NOT NULL CHECK (price > 0),
    qty          REAL    NOT NULL CHECK (qty > 0),
    mid_at_fill  REAL    NOT NULL CHECK (mid_at_fill > 0),
    liquidity    TEXT,
    fill_time    REAL
);
CREATE INDEX IF NOT EXISTS ix_fills_date_order ON fills (trade_date, order_id);
"""

# One row per parent order. Quantity-weighted averages of the per-fill execution and
# timing components; their sum is the implementation shortfall (bps, + = cost).
ORDERS_SQL = """
SELECT trade_date,
       order_id,
       MIN(symbol)                                                        AS symbol,
       MIN(side)                                                          AS side,
       MIN(grp)                                                           AS grp,
       SUM(qty)                                                           AS qty,
       SUM(price * qty)                                                   AS notional,
       SUM(side * (price - mid_at_fill) / arrival_mid * 1e4 * qty) / SUM(qty)       AS exec_bps,
       SUM(side * (mid_at_fill - arrival_mid) / arrival_mid * 1e4 * qty) / SUM(qty) AS timing_bps,
       SUM(CASE WHEN liquidity = 'passive' THEN qty ELSE 0 END) / SUM(qty)          AS passive_share
FROM fills
WHERE trade_date = :d
GROUP BY trade_date, order_id
"""

SUMMARY_SQL = """
WITH o AS ({orders})
SELECT {by}                                                         AS key,
       COUNT(*)                                                     AS orders,
       SUM(notional)                                                AS notional,
       SUM((exec_bps + timing_bps) * notional) / SUM(notional)      AS is_notional_wtd_bps,
       AVG(exec_bps + timing_bps)                                   AS is_mean_bps,
       SUM(exec_bps * notional) / SUM(notional)                     AS exec_bps,
       SUM(timing_bps * notional) / SUM(notional)                   AS timing_bps,
       AVG(passive_share)                                           AS passive_share
FROM o
GROUP BY {by}
ORDER BY is_notional_wtd_bps
"""


def connect(path: str = ":memory:") -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def ingest(con: sqlite3.Connection, fills: pd.DataFrame, trade_date: str, group: str | None = None) -> int:
    """Insert one day's fills (replacing any earlier load of the same date). Returns rows written."""
    df = pd.DataFrame({
        "trade_date": trade_date,
        "order_id": fills["order_id"].astype(str),
        "symbol": fills["symbol"].astype(str),
        "side": fills["side"].astype(int),
        "grp": fills[group].astype(str) if group else None,
        "arrival_mid": fills["arrival_mid"].astype(float),
        "price": fills["price"].astype(float),
        "qty": fills["qty"].astype(float),
        "mid_at_fill": fills["mid_at_fill"].astype(float),
        "liquidity": fills["liquidity"] if "liquidity" in fills.columns else None,
        "fill_time": fills["time"] if "time" in fills.columns else None,
    })
    with con:
        con.execute("DELETE FROM fills WHERE trade_date = ?", (trade_date,))
        df.to_sql("fills", con, if_exists="append", index=False)
    return len(df)


def orders(con: sqlite3.Connection, trade_date: str) -> pd.DataFrame:
    o = pd.read_sql_query(ORDERS_SQL, con, params={"d": trade_date})
    o["is_bps"] = o["exec_bps"] + o["timing_bps"]
    return o


def summary(con: sqlite3.Connection, trade_date: str, by: str = "grp") -> pd.DataFrame:
    if by not in ("grp", "symbol", "side"):
        raise ValueError("by must be grp, symbol or side")
    sql = SUMMARY_SQL.format(orders=ORDERS_SQL, by=by)
    return pd.read_sql_query(sql, con, params={"d": trade_date})


def dates(con: sqlite3.Connection) -> list[str]:
    return [r[0] for r in con.execute("SELECT DISTINCT trade_date FROM fills ORDER BY trade_date")]
