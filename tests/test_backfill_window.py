"""The 2015-2021 bhavcopy backfill (data task D1) must not enter studies registered on Nov 2021 onward."""
from datetime import date

import numpy as np

from imrl.alpha.panel import load_stocks
from imrl.market import ipo, returns
from imrl.market.common import REGISTERED_STOCK_START
from tests.test_market import _bar, _cm, _equity
from tests.test_market_phase3 import _sessions

IN = _sessions(40, REGISTERED_STOCK_START)
OLD = _sessions(30, date(2021, 9, 20))[:30]


def _index(con, days):
    for d in days:
        _bar(con, "NSE_IDX:NIFTY_50", d, 100.0)
        _bar(con, "NSE_IDX:NIFTY_500", d, 100.0)


def _snapshot(con):
    returns.build(con)
    ipo.build(con)
    p = load_stocks(con)
    return p, con.execute("SELECT * FROM ipo_listings ORDER BY ALL").fetchall()


def test_old_bars_change_neither_the_alpha_panel_nor_the_listings(con):
    _index(con, OLD + IN)
    old, new = _equity(con, "INE000000099"), _equity(con, "INE000000088")
    con.execute("UPDATE instruments SET source_symbol = 'X'")
    px = 50.0
    for d in IN:
        px, prev = px * 1.01, px
        _cm(con, old, d, px, prev)
        if d >= IN[20]:
            _cm(con, new, d, 10.0, 10.0)
    con.execute("UPDATE cm_bar_extras SET symbol = 'OLDCO' WHERE isin = 'INE000000099'")
    con.execute("UPDATE cm_bar_extras SET symbol = 'NEWCO' WHERE isin = 'INE000000088'")
    before, listed = _snapshot(con)
    assert [r[1] for r in listed] == ["NEWCO"]

    gone = _equity(con, "INE000000077")                 # delisted before the window: must not add a column
    for d in OLD:
        _cm(con, old, d, 50.0, 50.0)
        _cm(con, gone, d, 7.0, 7.0)
    con.execute("UPDATE cm_bar_extras SET symbol = 'OLDCO' WHERE isin = 'INE000000099'")
    after, listed2 = _snapshot(con)
    assert con.execute("SELECT count(*) FROM returns_daily WHERE obs_date < ?", [IN[0]]).fetchone()[0] > 0
    assert after.dates == before.dates and after.ids == before.ids and listed2 == listed
    for k in ("r", "close", "turnover", "eq", "bench"):
        assert np.array_equal(getattr(after, k), getattr(before, k), equal_nan=k != "eq"), k
    # a new study can still ask for the longer history explicitly
    assert load_stocks(con, start=OLD[0]).dates[0] == OLD[0]
