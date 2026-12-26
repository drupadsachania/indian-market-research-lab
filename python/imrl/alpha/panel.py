"""Date x instrument matrices for cross-sectional research, loaded once from DuckDB.

Stocks: NSE main-board instruments (INE ISIN, series EQ at least once). Returns are `returns_daily`
log returns against NSE's *published* previous close, so splits and bonuses do not create jumps.
Returns marked `flagged` by validation (corrupt/unadjusted corporate-action jumps) are treated as missing.
Stock returns are converted to total returns by `attach_dividends()` on each ex-date.

Sectors: NSE sector and thematic price indices, close-to-close log returns."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import duckdb
import numpy as np

from imrl.market.common import REGISTERED_STOCK_START

STOCK_SOURCES = ("nse_cm_bhavcopy", "nse_cm_bhavcopy_legacy")


@dataclass
class Panel:
    kind: str                      # stocks | sectors
    dates: list[date]
    ids: list[str]
    names: list[str]
    r: np.ndarray                  # (T, N) daily log returns, NaN = no return that session
    close: np.ndarray              # (T, N) unadjusted close, NaN = not traded
    turnover: np.ndarray           # (T, N) traded value in rupees (NaN for indices)
    eq: np.ndarray                 # (T, N) bool: traded in series EQ that session (all True for indices)
    bench: np.ndarray              # (T,) benchmark log return (Nifty 500)
    meta: dict = field(default_factory=dict)

    def index_of(self, d: date) -> int:
        return self.dates.index(d)


def _bench(con, bench_id: str, dates: list[date]) -> np.ndarray:
    rows = dict(con.execute("SELECT obs_date, ret_log FROM returns_daily WHERE instrument_id = ? AND quality = 'validated'",
                            [bench_id]).fetchall())
    return np.array([rows.get(d, np.nan) for d in dates], float)


def _dates(arr) -> list[date]:
    return [d.astype("datetime64[D]").item() for d in np.asarray(arr)]


def load_stocks(con: duckdb.DuckDBPyConnection, bench_id: str = "NSE_IDX:NIFTY_500",
                start: date = REGISTERED_STOCK_START) -> Panel:
    """Bars before `start` are ignored, so the 2015-2021 backfill cannot enter the pre-registered samples."""
    src = ", ".join(f"'{s}'" for s in STOCK_SOURCES)
    cal = con.execute(f"SELECT DISTINCT obs_date FROM price_bars WHERE source_id IN ({src}) AND obs_date >= ? ORDER BY 1",
                      [start]).fetchnumpy()["obs_date"]
    dates = _dates(cal)
    ids = [r[0] for r in con.execute(f"""SELECT DISTINCT instrument_id FROM cm_bar_extras
                                         WHERE series = 'EQ' AND isin LIKE 'INE%' AND source_id IN ({src})
                                           AND obs_date >= ? ORDER BY 1""", [start]).fetchall()]
    names = dict(con.execute("SELECT instrument_id, name FROM instruments").fetchall())
    T, N = len(dates), len(ids)
    con.execute("CREATE OR REPLACE TEMP TABLE _alpha_ids AS SELECT unnest(?::VARCHAR[]) AS instrument_id, "
                "generate_subscripts(?::VARCHAR[], 1) - 1 AS ii", [ids, ids])
    con.execute("CREATE OR REPLACE TEMP TABLE _alpha_dates AS SELECT unnest(?::DATE[]) AS obs_date, "
                "generate_subscripts(?::DATE[], 1) - 1 AS di", [dates, dates])
    # One row per (instrument, date): UDiFF preferred where both bhavcopy formats exist.
    a = con.execute(f"""
        WITH p AS (
            SELECT p.instrument_id, p.obs_date, p.source_id, p.close, p.turnover
            FROM price_bars p JOIN _alpha_ids USING (instrument_id)
            WHERE p.source_id IN ({src})
            QUALIFY row_number() OVER (PARTITION BY p.instrument_id, p.obs_date ORDER BY p.source_id = 'nse_cm_bhavcopy' DESC) = 1)
        SELECT i.ii, d.di, p.close, p.turnover,
               CASE WHEN r.quality = 'validated' THEN r.ret_log END AS ret_log,
               coalesce(x.series = 'EQ', false) AS eq
        FROM p JOIN _alpha_ids i USING (instrument_id) JOIN _alpha_dates d USING (obs_date)
        LEFT JOIN returns_daily r ON r.instrument_id = p.instrument_id AND r.obs_date = p.obs_date AND r.source_id = p.source_id
        LEFT JOIN cm_bar_extras x ON x.instrument_id = p.instrument_id AND x.obs_date = p.obs_date AND x.source_id = p.source_id
    """).fetchnumpy()
    ii, di = a["ii"].astype(int), a["di"].astype(int)
    r = np.full((T, N), np.nan)
    close = np.full((T, N), np.nan)
    turn = np.full((T, N), np.nan)
    eq = np.zeros((T, N), bool)
    r[di, ii] = np.asarray(a["ret_log"], float)
    r[:1] = np.nan                 # the first session's return belongs to the day before the window
    close[di, ii] = np.asarray(a["close"], float)
    turn[di, ii] = np.asarray(a["turnover"], float)
    eq[di, ii] = np.asarray(a["eq"], bool)
    n_flagged = con.execute(
        f"SELECT count(*) FROM returns_daily WHERE source_id IN ({src}) AND quality != 'validated' AND obs_date >= ?",
        [start]).fetchone()[0]
    return Panel("stocks", dates, ids, [names.get(i, i) for i in ids], r, close, turn, eq, _bench(con, bench_id, dates),
                 meta={"n_flagged_returns": int(n_flagged)})


def attach_futures_basis(con: duckdb.DuckDBPyConnection, p: Panel, min_days: int = 5) -> None:
    """p.meta['basis'][t, j] = annualised basis of stock j's nearest single-stock future with at least
    `min_days` calendar days to expiry: (settle / underlying - 1) x 365 / days. NaN without a future.
    NSE F&O bhavcopy, stored from Jul 2024 only."""
    col = {iid: j for j, iid in enumerate(p.ids)}
    row = {d: k for k, d in enumerate(p.dates)}
    basis = np.full(p.r.shape, np.nan)
    for d, iid, b in con.execute(f"""
            WITH f AS (
                SELECT obs_date, underlying, expiry, settle, underlying_price, date_diff('day', obs_date, expiry) AS days
                FROM fo_bars WHERE instrument_type = 'STF' AND settle > 0 AND underlying_price > 0
                  AND date_diff('day', obs_date, expiry) >= {int(min_days)}
                QUALIFY row_number() OVER (PARTITION BY obs_date, underlying ORDER BY expiry) = 1),
            m AS (SELECT DISTINCT obs_date, symbol, instrument_id FROM cm_bar_extras WHERE series = 'EQ')
            SELECT f.obs_date, m.instrument_id, (f.settle / f.underlying_price - 1) * 365.0 / f.days
            FROM f JOIN m ON m.obs_date = f.obs_date AND m.symbol = f.underlying""").fetchall():
        if d in row and iid in col:
            basis[row[d], col[iid]] = b
    p.meta["basis"] = basis


def _symbol_map(con) -> dict[tuple, str]:
    """(obs_date, symbol) -> instrument_id for main-board/SME series, from the bhavcopy extras."""
    return {(d, s): i for d, s, i in con.execute("""
        SELECT obs_date, symbol, arg_max(instrument_id, series = 'EQ') FROM cm_bar_extras
        WHERE series IN ('EQ', 'BE', 'BZ', 'SM', 'ST', 'SZ') GROUP BY 1, 2""").fetchall()}


def attach_market_cap(con: duckdb.DuckDBPyConnection, p: Panel) -> dict:
    """p.meta['mcap'][t, j]: market cap in rupees. From NSE's mcap file where one exists on or before t
    (point in time, carried forward between files); before a stock's first file, back-cast from that first
    value with the stock's own split-adjusted PRICE returns (shares assumed constant: issuance and buybacks
    before the first file are missed). p.meta['mcap_backcast'] marks the back-cast cells.
    Must run before attach_dividends (it needs price returns)."""
    if not _has_table(con, "market_cap_daily"):
        return {"mcap_rows": 0}
    smap = _symbol_map(con)
    col = {iid: j for j, iid in enumerate(p.ids)}
    row = {d: k for k, d in enumerate(p.dates)}
    obs = np.full(p.r.shape, np.nan)
    n = 0
    for d, sym, mc in con.execute("""SELECT obs_date, symbol, arg_max(market_cap, series = 'EQ') FROM market_cap_daily
                                     WHERE market_cap > 0 GROUP BY 1, 2""").fetchall():
        iid = smap.get((d, sym))
        if iid in col and d in row:
            obs[row[d], col[iid]] = mc
            n += 1
    T, N = obs.shape
    # Anchor A = log(file mcap) - C, with C the cumulative price log return. Between files, log mcap =
    # latest anchor + C (the file value moved by the stock's own return since); before the first file,
    # the first anchor + C (back-cast).
    C = np.cumsum(np.nan_to_num(p.r), 0)
    valid = np.isfinite(obs)
    A = np.where(valid, np.log(np.where(valid, obs, 1.0)) - C, np.nan)
    idx = np.maximum.accumulate(np.where(valid, np.arange(T)[:, None], -1), 0)
    has_file = valid.any(0)
    first = np.where(has_file, valid.argmax(0), 0)
    cols = np.arange(N)
    A_ff = np.where(idx >= 0, A[np.maximum(idx, 0), cols], A[first, cols][None, :])
    back = (idx < 0) & has_file[None, :]
    traded = np.isfinite(p.close)
    mcap = np.where(traded & has_file[None, :], np.exp(A_ff + C), np.nan)
    p.meta["mcap"], p.meta["mcap_backcast"] = mcap, back & traded
    return {"mcap_rows": n, "first_file": str(p.dates[int(np.min(np.flatnonzero(np.isfinite(obs).any(1))))]) if n else None}


def attach_dividends(con: duckdb.DuckDBPyConnection, p: Panel, max_yield: float = 0.5) -> dict:
    """Turn price returns into TOTAL returns: on each ex-date, r = ln(exp(r) + D / P_prev), where P_prev is
    NSE's published previous close (the base of that day's return). p.meta['divret'][t, j] = D / P_prev.
    Dividends worth more than `max_yield` of the price are treated as errors and skipped (counted)."""
    if not _has_table(con, "corporate_action_sightings"):
        return {"dividends": 0}
    from imrl.loaders import nse_pr
    smap = _symbol_map(con)
    col = {iid: j for j, iid in enumerate(p.ids)}
    row = {d: k for k, d in enumerate(p.dates)}
    base = {(i, d): b for i, d, b in con.execute("""SELECT instrument_id, obs_date, base_close FROM returns_daily
                                                   WHERE source_id IN ('nse_cm_bhavcopy', 'nse_cm_bhavcopy_legacy')
                                                   AND base_close > 0""").fetchall()}
    divret = np.zeros(p.r.shape)
    used = skipped = unmatched = 0
    for sym, ex, amount, _ in nse_pr.dividends(con):
        iid = smap.get((ex, sym))
        if iid not in col or ex not in row or (iid, ex) not in base:
            unmatched += 1
            continue
        k, j = row[ex], col[iid]
        y = amount / base[(iid, ex)]
        if y > max_yield or not np.isfinite(p.r[k, j]):
            skipped += 1
            continue
        divret[k, j] += y
        used += 1
    ok = divret > 0
    p.r[ok] = np.log(np.exp(p.r[ok]) + divret[ok])
    p.meta["divret"] = divret
    p.meta["total_return"] = True
    return {"dividends": used, "skipped_implausible_or_no_return": skipped, "unmatched": unmatched}


def _has_table(con, t: str) -> bool:
    return con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [t]).fetchone()[0] > 0


def load_sectors(con: duckdb.DuckDBPyConnection, exclude: list[str], bench_id: str = "NSE_IDX:NIFTY_500") -> Panel:
    ids_names = con.execute("""SELECT instrument_id, name FROM instruments
                               WHERE source_id = 'nse_index_close' AND category IN ('sector', 'thematic') ORDER BY 1""").fetchall()
    ids_names = [(i, n) for i, n in ids_names if i not in set(exclude)]
    ids = [i for i, _ in ids_names]
    dates = [r[0] for r in con.execute("""SELECT DISTINCT obs_date FROM price_bars WHERE instrument_id = ? ORDER BY 1""",
                                       [bench_id]).fetchall()]
    pos = {d: k for k, d in enumerate(dates)}
    T, N = len(dates), len(ids)
    r = np.full((T, N), np.nan)
    close = np.full((T, N), np.nan)
    for j, iid in enumerate(ids):
        for d, c in con.execute("SELECT obs_date, close FROM price_bars WHERE instrument_id = ?", [iid]).fetchall():
            if d in pos:
                close[pos[d], j] = c
        for d, x in con.execute("SELECT obs_date, ret_log FROM returns_daily WHERE instrument_id = ? AND quality = 'validated'",
                                [iid]).fetchall():
            if d in pos:
                r[pos[d], j] = x
    return Panel("sectors", dates, ids, [n for _, n in ids_names], r, close, np.full((T, N), np.nan),
                 ~np.isnan(close), _bench(con, bench_id, dates))
