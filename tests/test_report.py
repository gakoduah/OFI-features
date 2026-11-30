import pandas as pd
import pytest
from ofi_lab.report import validate, build


def fills():
    return pd.DataFrame({"order_id": [1, 1, 2, 3], "symbol": ["A", "A", "A", "B"], "side": [1, 1, -1, 1],
                         "arrival_mid": [10.0, 10.0, 10.0, 20.0], "price": [10.01, 10.02, 9.99, 20.0],
                         "qty": [100, 100, 50, 10], "mid_at_fill": [10.0, 10.01, 10.0, 19.99],
                         "liquidity": ["aggressive", "aggressive", "aggressive", "passive"],
                         "strategy": ["x", "x", "y", "y"]})


def test_validate_clean_and_dirty():
    assert validate(fills()) == []
    bad = fills(); bad.loc[0, "side"] = 0; bad.loc[1, "price"] = 50
    issues = validate(bad)
    assert any("side" in i for i in issues) and any("5%" in i for i in issues)
    assert validate(fills().drop(columns="qty")) == ["missing column: qty"]


def test_build_html():
    h = build(fills(), group="strategy")
    assert h.startswith("<!doctype html>") and "Summary by strategy" in h and "data:image/png;base64" in h
    with pytest.raises(ValueError):
        build(fills().drop(columns="price"))
