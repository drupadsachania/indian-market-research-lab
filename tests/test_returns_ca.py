"""Bonus/split ex-date returns: NSE's published previous close is rarely adjusted, so returns_daily
multiplies the base by the corporate action's price factor (returns-v2)."""
from datetime import date

import pytest

from imrl.market import breadth, returns

D0, D1, D2 = date(2026, 11, 4), date(2026, 11, 5), date(2026, 11, 6)


@pytest.mark.parametrize("purpose, expected", [
    ("BONUS 1:4", {"bonus": 0.8}),
    ("BONUS 2:5", {"bonus": 5 / 7}),
    ("Bonus 1 : 1", {"bonus": 0.5}),
    ("FVSPLT FRM RS 10 TO RS 2", {"split": 0.2}),
    ("FACE VALUE SPLIT (SUB-DIVISION) - FROM RS 10/- PER SHARE TO RE 1/- PER SHARE", {"split": 0.1}),
    ("FV SPLIT FROM RS.5 TO RE.1", {"split": 0.2}),
    ("CONSOLIDATION FROM RE 1 TO RS 10", {"split": 10.0}),
    ("CNSLDATNRE1 TO RS10", {"split": 10.0}),
    ("FVSPLT FRMRS 100 TO RE 1", {"split": 0.01}),
    ("FVSPLT FRM RS 5TO RE 1", {"split": 0.2}),
    ("FVSPLT RS100 TO RS2PERSH", {"split": 0.02}),
    ("FV SPLT FRM RS 177.27 TO", {}),
    ("INTERIM DIVIDEND RS 2 AND BONUS 1:1", {"bonus": 0.5}),
    ("INTDIV - RS 4 PER SH", {}),
    ("BONUS", {}),
])
def test_ca_factors_parse(purpose, expected):
    got = returns.ca_factors(purpose)
    assert got.keys() == expected.keys()
    for k, v in expected.items():
        assert got[k] == pytest.approx(v)


def _stock(con, iid, sym, closes_prevs):
    for d, close, prev in closes_prevs:
        con.execute("INSERT INTO price_bars VALUES (?,?,?,?,?,?,1000,1e9,'nse_cm_bhavcopy','daily',NULL,"
                    "TIMESTAMP '2026-11-07 12:00:00','validated','f','t')", [iid, d, close, close, close, close])
        con.execute("INSERT INTO cm_bar_extras VALUES (?, ?, 'nse_cm_bhavcopy', ?, 'EQ', ?, ?, NULL, 1)",
                    [iid, d, sym, iid.split(":")[2], prev])


def _sighting(con, sym, ex, purpose, kind):
    con.execute("INSERT INTO corporate_action_sightings VALUES (?, ?, 'EQ', ?, ?, NULL, NULL, ?, ?, ?, NULL, 'raw')",
                [date(2026, 11, 2), sym, sym, ex, ex, purpose, kind])


def test_small_bonus_ex_date_is_adjusted_not_a_fake_fall(con):
    # 1:4 bonus on D2: price 100 -> 80.5 is +0.625% for a holder, not -19.5%. NSE's prev close unadjusted.
    _stock(con, "NSE:EQ:INE000000011", "SMALLB", [(D0, 100.0, 99.0), (D1, 100.0, 100.0), (D2, 80.5, 100.0)])
    # same action, but NSE DID publish an adjusted previous close (80): no second adjustment
    _stock(con, "NSE:EQ:INE000000012", "ADJB", [(D0, 100.0, 99.0), (D1, 100.0, 100.0), (D2, 80.5, 80.0)])
    # 1:1 bonus with two sightings that disagree on the ratio: no factor, the quality flag still applies
    _stock(con, "NSE:EQ:INE000000013", "CONFL", [(D0, 100.0, 99.0), (D1, 100.0, 100.0), (D2, 50.5, 100.0)])
    _sighting(con, "SMALLB", D2, "BONUS 1:4", "bonus")
    _sighting(con, "ADJB", D2, "BONUS 1:4", "bonus")
    _sighting(con, "CONFL", D2, "BONUS 1:1", "bonus")
    _sighting(con, "CONFL", D2, "BONUS 1:2", "bonus")
    res = returns.build(con)
    assert res["ca_adjusted"] == 1 and res["ca_factors"] == 2
    got = {iid: (f, r, q, base) for iid, f, r, q, base in con.execute(
        "SELECT instrument_id, ca_factor, ret_simple, quality, base_close FROM returns_daily WHERE obs_date = ?", [D2]).fetchall()}
    f, r, q, base = got["NSE:EQ:INE000000011"]
    assert f == pytest.approx(0.8) and base == pytest.approx(80.0) and r == pytest.approx(0.00625) and q == "validated"
    f, r, q, _ = got["NSE:EQ:INE000000012"]
    assert f is None and r == pytest.approx(0.00625) and q == "validated"
    f, r, q, _ = got["NSE:EQ:INE000000013"]
    assert f is None and q == "flagged"                                   # -49.5% unadjusted, bonus sighting nearby
    other = con.execute("SELECT count(*) FROM returns_daily WHERE obs_date = ? AND ca_factor IS NOT NULL", [D1]).fetchone()[0]
    assert other == 0                                                     # only the ex-date itself is adjusted


def test_sighting_on_a_day_without_the_drop_is_not_applied(con):
    # Sighting says 1:1 bonus on D1, but the price only halves on D2 (ex-date shifted in the notice).
    _stock(con, "NSE:EQ:INE000000031", "SHIFT", [(D0, 100.0, 99.0), (D1, 101.0, 100.0), (D2, 51.0, 101.0)])
    _sighting(con, "SHIFT", D1, "BONUS 1:1", "bonus")
    returns.build(con)
    got = dict((d, (f, r, q)) for d, f, r, q in con.execute(
        "SELECT obs_date, ca_factor, ret_simple, quality FROM returns_daily ORDER BY obs_date").fetchall())
    f, r, q = got[D1]
    assert f is None and r == pytest.approx(0.01) and q == "validated"   # no fake +102%
    f, r, q = got[D2]
    assert f is None and q == "flagged"                                   # real drop a day later: still caught


def test_split_ex_date_adjusted_and_breadth_counts_it_as_an_advance(con):
    _stock(con, "NSE:EQ:INE000000021", "SPLITCO", [(D0, 500.0, 495.0), (D1, 500.0, 500.0), (D2, 101.0, 500.0)])
    _sighting(con, "SPLITCO", D2, "FVSPLT FRM RS 10 TO RS 2", "split")
    returns.build(con)
    f, r, q = con.execute("SELECT ca_factor, ret_simple, quality FROM returns_daily WHERE obs_date = ?", [D2]).fetchone()
    assert f == pytest.approx(0.2) and r == pytest.approx(0.01) and q == "validated"
    breadth.build(con)
    adv, dec = con.execute("SELECT advances, declines FROM breadth_daily WHERE obs_date = ?", [D2]).fetchone()
    assert (adv, dec) == (1, 0)
