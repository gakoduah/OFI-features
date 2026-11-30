import numpy as np
import pandas as pd
import pytest
from ofi_lab.execution import Replay, ac_schedule, run_order


def toy_replay():
    # two events; level k ask = 10.01 + 0.01k, size 100 ; bid = 10.00 - 0.01k, size 100
    book = np.zeros((4, 40))
    for i in range(4):
        for k in range(10):
            book[i, 4 * k:4 * k + 4] = [100_100 + 100 * k, 100, 100_000 - 100 * k, 100]
    msg = pd.DataFrame({"time": [0.0, 1.0, 2.0, 3.0], "type": [1, 4, 4, 1], "oid": range(4),
                        "size": [100, 30, 80, 100], "price": [100_000, 99_900, 99_800, 100_000],
                        "dir": [1, 1, 1, 1]})
    return Replay(msg, book)


def test_market_walks_book():
    rp = toy_replay()
    f = rp.market(+1, 150, 0.5)                      # 100 @ 10.01 + 50 @ 10.02
    assert f.price == pytest.approx((100 * 10.01 + 50 * 10.02) / 150)
    assert f.mid == pytest.approx(10.005)
    g = rp.market(-1, 100, 0.5)
    assert g.price == pytest.approx(10.00)


def test_passive_trade_through_and_fallback():
    rp = toy_replay()
    fills = rp.passive(+1, 100, 0.5, window=2.0)     # bid 10.00; trade-through at 9.99 at t=1
    assert fills[0].liquidity == "passive" and fills[0].qty == 100 and fills[0].price == pytest.approx(10.00)
    assert fills[0].time == 1.0
    none = rp.passive(+1, 100, 0.5, window=0.4)       # nothing trades by t=0.9 -> full fallback
    assert len(none) == 1 and none[0].liquidity == "aggressive" and none[0].qty == 100


def test_passive_queue_position():
    book = np.zeros((4, 40))
    for i in range(4):
        for k in range(10):
            book[i, 4 * k:4 * k + 4] = [100_100 + 100 * k, 100, 100_000 - 100 * k, 300]
    msg = pd.DataFrame({"time": [0.0, 1.0, 2.0, 3.0], "type": [1, 4, 4, 4], "oid": range(4),
                        "size": [10, 250, 100, 500], "price": [100_000] * 4, "dir": [1, 1, 1, 1]})
    rp = Replay(msg, book)
    f = rp.passive(+1, 100, 0.5, window=2.0)          # 300 ahead; 350 executed at our price by t=2
    assert f[0].liquidity == "passive" and f[0].qty == 50 and f[0].time == 2.0
    assert f[1].liquidity == "aggressive" and f[1].qty == 50


def test_ac_schedule():
    n0 = ac_schedule(3000, 30, 0.0)
    assert n0.sum() == 3000 and (n0 == 100).all()     # kT=0 is TWAP
    n3 = ac_schedule(3000, 30, 3.0)
    assert n3.sum() == 3000 and n3[0] > n3[-1] and (np.diff(n3) <= 1).all()


def test_signal_timing_always_completes():
    rp = toy_replay()
    for sgn in (+1, -1):                              # signal always says "wait"
        fills = run_order(rp, "signal_timing", +1, 300, 0.0, 30, 0.1,
                          pred=lambda s: -sgn * 50.0, params={"theta": 0.5})
        assert sum(f.qty for f in fills) == 300


def test_combined_completes_and_mixes_liquidity():
    rp = toy_replay()
    fills = run_order(rp, "signal_combined", +1, 300, 0.0, 30, 0.1,
                      pred=lambda s: 0.0, params={"theta": 0.1, "kappa": 0.3})
    assert sum(f.qty for f in fills) == 300
