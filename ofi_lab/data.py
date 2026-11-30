"""Loading and auditing LOBSTER message/order-book files."""
from __future__ import annotations
import glob
import numpy as np
import pandas as pd

MSG_COLS = ["time", "type", "oid", "size", "price", "dir"]
PLACEHOLDER = 9_999_999_999          # LOBSTER price for an empty level
PRICE_SCALE = 1e4                    # LOBSTER prices are dollars * 1e4
TICK = 100                           # one cent in LOBSTER price units


def load(data_dir: str, ticker: str):
    """Return (messages DataFrame, book ndarray of shape (n, 40))."""
    mp = glob.glob(f"{data_dir}/{ticker}_*_message_10.csv")[0]
    bp = glob.glob(f"{data_dir}/{ticker}_*_orderbook_10.csv")[0]
    msg = pd.read_csv(mp, header=None, names=MSG_COLS)
    book = pd.read_csv(bp, header=None).values.astype(float)
    return msg, book


def split_book(book: np.ndarray):
    """Ask prices, ask sizes, bid prices, bid sizes, each (n, levels)."""
    return book[:, 0::4], book[:, 1::4], book[:, 2::4], book[:, 3::4]


def audit(msg: pd.DataFrame, book: np.ndarray) -> dict:
    """Data-quality checks run before any analysis. All booleans should be True and all
    counts zero for a clean file."""
    ap, asz, bp, bsz = split_book(book)
    return {
        "events": int(len(msg)),
        "rows_match": bool(len(msg) == len(book)),
        "timestamps_monotone": bool((np.diff(msg["time"].values) >= 0).all()),
        "crossed_or_locked": int((ap[:, 0] <= bp[:, 0]).sum()),
        "placeholder_levels": int(((np.abs(ap) >= PLACEHOLDER) | (np.abs(bp) >= PLACEHOLDER)).sum()),
        "ask_sorted": bool((np.diff(ap, axis=1) > 0).all()),
        "bid_sorted": bool((np.diff(bp, axis=1) < 0).all()),
        "nonpositive_sizes": int(((asz <= 0) | (bsz <= 0)).sum()),
        "halts": int((msg["type"] == 7).sum()),
    }
