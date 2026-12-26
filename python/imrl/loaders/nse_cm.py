"""NSE capital-market bhavcopy (legacy and UDiFF formats) -> price_bars + cm_bar_extras.

Per file (zip): extract -> check columns -> one date equal to the requested date -> keep the
security classes the lab covers -> register new instruments -> validate -> quarantine bad rows ->
insert. File-level problems reject the file. Row-level errors QUARANTINE the row (not inserted,
logged in quality_issues), because one odd security must not discard a 2,700-row day.

Identity: instrument_id = 'NSE:<series>:<ISIN>'. Prices are unadjusted (corporate actions later).
"""
from __future__ import annotations

import shutil
import tempfile
import zipfile
from collections import Counter

import duckdb

from imrl.config import Settings, utc_now
from imrl.storage import raw_path
from imrl.validation import Issue, check_price_bars, save_issues

LOADER = "nse_cm"
VERSION = "1"
FORMATS = {
    "nse_cm_bhavcopy": dict(  # UDiFF
        date="TradDt", date_fmt="%Y-%m-%d", series="SctySrs", isin="ISIN", symbol="TckrSymb",
        name="FinInstrmNm", open="OpnPric", high="HghPric", low="LwPric", close="ClsPric", last="LastPric",
        prev="PrvsClsgPric", volume="TtlTradgVol", value="TtlTrfVal", trades="TtlNbOfTxsExctd"),
    "nse_cm_bhavcopy_legacy": dict(
        date="TIMESTAMP", date_fmt="%d-%b-%Y", series="SERIES", isin="ISIN", symbol="SYMBOL", name=None,
        open="OPEN", high="HIGH", low="LOW", close="CLOSE", last="LAST", prev="PREVCLOSE",
        volume="TOTTRDQTY", value="TOTTRDVAL", trades="TOTALTRADES"),
}
# (asset_class, category) from ISIN prefix + series. Anything else is skipped and counted.
CLASSIFY_SQL = """CASE
    WHEN isin LIKE 'INF%' THEN 'etf'
    WHEN isin LIKE 'INE%' AND series IN ('EQ','BE','BZ') THEN 'equity'
    WHEN isin LIKE 'INE%' AND series IN ('SM','ST','SZ') THEN 'equity'
    WHEN series = 'GB' THEN 'sgb'
    WHEN series = 'GS' THEN 'gsec'
    WHEN series = 'TB' THEN 'tbill'
    WHEN series = 'SG' THEN 'sdl'
    WHEN series IN ('RR','IV') THEN 'reit_invit'
    END"""
CATEGORY_SQL = """CASE WHEN series IN ('SM','ST','SZ') THEN 'sme' WHEN series IN ('BE','BZ') THEN 'trade_for_trade'
                       ELSE lower(series) END"""


def _num(col):
    return f"TRY_CAST(NULLIF(trim(r.\"{col}\"), '-') AS DOUBLE)"


def _ledger(con, file_id, run_id, status, c, detail):
    con.execute("INSERT OR REPLACE INTO file_loads VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [file_id, LOADER, VERSION, status, c.get("obs_date"), c.get("rows_in_file"),
                 c.get("rows_mapped"), c.get("rows_inserted", 0), c.get("rows_existing", 0), detail, run_id, utc_now()])


def _reject(con, file_id, run_id, issues, counts, detail):
    save_issues(con, issues, run_id)
    _ledger(con, file_id, run_id, "rejected", counts, detail)
    return {"file_id": file_id, "status": "rejected", "detail": detail, **counts}


def load_file(settings: Settings, con: duckdb.DuckDBPyConnection, file_id: str, run_id: str | None = None) -> dict:
    source_id, retrieved = con.execute("SELECT source_id, retrieved_at_utc FROM raw_files WHERE file_id=?",
                                       [file_id]).fetchone()
    fmt = FORMATS[source_id]
    target = con.execute("SELECT max(target_date) FROM fetch_events WHERE file_id=? AND outcome='archived'",
                         [file_id]).fetchone()[0]
    counts: dict = {}
    tmp = tempfile.mkdtemp(dir=settings.processed_dir)
    try:
        with zipfile.ZipFile(raw_path(settings, con, file_id)) as z:
            members = [m for m in z.namelist() if m.lower().endswith(".csv")]
            if len(members) != 1:
                return _reject(con, file_id, run_id, [Issue("source_schema", LOADER, "error", file_id,
                               f"expected one CSV in zip, found {members}")], counts, "unexpected zip contents")
            csv_path = z.extract(members[0], tmp).replace("\\", "/")
        con.execute(f"CREATE OR REPLACE TEMP TABLE cm_raw AS SELECT * FROM read_csv('{csv_path}', header=true, all_varchar=true)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    cols = {r[0] for r in con.execute("DESCRIBE cm_raw").fetchall()}
    missing = [c for k, c in fmt.items() if k not in ("date_fmt",) and c and c not in cols]
    if missing:
        return _reject(con, file_id, run_id, [Issue("source_schema", LOADER, "error", file_id, f"missing {missing}")],
                       counts, f"source columns missing: {missing}")
    counts["rows_in_file"] = con.execute("SELECT count(*) FROM cm_raw").fetchone()[0]
    # NSE wrote a two-digit year in one legacy file (cm13JUL2020bhav.csv: '13-Jul-20', read as year 20).
    # The date must still equal the requested one below.
    dates = [r[0] for r in con.execute(f"""
        SELECT DISTINCT CASE WHEN year(d) < 100 THEN (d + INTERVAL 2000 YEAR)::DATE ELSE d END
        FROM (SELECT try_strptime(trim("{fmt['date']}"), '{fmt['date_fmt']}')::DATE AS d FROM cm_raw)""").fetchall()]
    if len(dates) != 1 or dates[0] is None:
        return _reject(con, file_id, run_id, [Issue("file_date", LOADER, "error", file_id, f"dates {dates}")],
                       counts, "bad or mixed dates")
    obs_date = counts["obs_date"] = dates[0]
    if target is not None and obs_date != target:
        return _reject(con, file_id, run_id, [Issue("file_date_mismatch", LOADER, "error", file_id,
                       f"file dated {obs_date}, requested {target}")], counts, f"file dated {obs_date}, requested {target}")

    name_expr = f"trim(r.\"{fmt['name']}\")" if fmt["name"] else "NULL"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE cm_cls AS
        SELECT *, {CLASSIFY_SQL} AS asset_class, {CATEGORY_SQL} AS category,
               'NSE:' || series || ':' || isin AS instrument_id
        FROM (SELECT trim(r."{fmt['isin']}") AS isin, trim(r."{fmt['series']}") AS series,
                     trim(r."{fmt['symbol']}") AS symbol, {name_expr} AS name,
                     {_num(fmt['open'])} AS open, {_num(fmt['high'])} AS high, {_num(fmt['low'])} AS low,
                     {_num(fmt['close'])} AS close, {_num(fmt['last'])} AS last_price, {_num(fmt['prev'])} AS prev_close,
                     {_num(fmt['volume'])} AS volume, {_num(fmt['value'])} AS turnover,
                     TRY_CAST({_num(fmt['trades'])} AS BIGINT) AS trades
              FROM cm_raw r)""")
    skipped = dict(con.execute("SELECT series, count(*) FROM cm_cls WHERE asset_class IS NULL GROUP BY 1").fetchall())
    counts["rows_mapped"] = con.execute("SELECT count(*) FROM cm_cls WHERE asset_class IS NOT NULL").fetchone()[0]

    # register instruments seen for the first time (metadata; observations are never edited)
    con.execute("""INSERT INTO instruments
        SELECT DISTINCT ON (instrument_id) instrument_id, coalesce(name, symbol), asset_class, category, 'NSE', ?,
               symbol, isin, 'INR', 'daily', TRUE, 'auto-registered from bhavcopy'
        FROM cm_cls c WHERE asset_class IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM instruments i WHERE i.instrument_id = c.instrument_id)""", [source_id])

    con.execute(f"""CREATE OR REPLACE TEMP TABLE cm_stg AS
        SELECT instrument_id, ?::DATE AS obs_date, open, high, low, close, volume, turnover, ? AS source_id,
               'daily' AS frequency, NULL::TIMESTAMP AS published_at_utc, ?::TIMESTAMP AS retrieved_at_utc,
               'unchecked' AS quality_status, ? AS raw_file_id, ? AS processing_version
        FROM cm_cls WHERE asset_class IS NOT NULL""",
                [obs_date, source_id, retrieved, file_id, settings.processing_version])
    con.execute("""CREATE OR REPLACE TEMP TABLE cm_check AS
        SELECT * FROM cm_stg
        UNION ALL
        SELECT p.* FROM price_bars p
        JOIN (SELECT instrument_id, max(obs_date) AS d FROM price_bars
              WHERE source_id = ? AND obs_date < ? GROUP BY 1) m
          ON p.instrument_id = m.instrument_id AND p.obs_date = m.d AND p.source_id = ?""",
                [source_id, obs_date, source_id])
    keys = {r[0] for r in con.execute(
        "SELECT instrument_id || '|' || CAST(obs_date AS VARCHAR) || '|' || source_id FROM cm_stg").fetchall()}
    issues = [i for i in check_price_bars(con, "cm_check", settings) if i.record_key in keys]
    # stored rows with different values: never overwrite, quarantine
    same = " AND ".join(f"p.{c} IS NOT DISTINCT FROM s.{c}" for c in ("open", "high", "low", "close", "volume", "turnover"))
    for (k,) in con.execute(f"""SELECT s.instrument_id || '|' || CAST(s.obs_date AS VARCHAR) || '|' || s.source_id
                                FROM cm_stg s JOIN price_bars p USING (instrument_id, obs_date, source_id)
                                WHERE NOT ({same})""").fetchall():
        issues.append(Issue("conflicting_revision", "price_bars", "error", k, "stored values differ; not overwritten"))
    bad = sorted({i.record_key for i in issues if i.severity == "error"})
    flagged = sorted({i.record_key for i in issues if i.severity == "warning"} - set(bad))
    keyexpr = "s.instrument_id || '|' || CAST(s.obs_date AS VARCHAR) || '|' || s.source_id"

    con.execute("BEGIN")
    try:
        counts["rows_existing"] = con.execute(
            "SELECT count(*) FROM cm_stg s JOIN price_bars p USING (instrument_id, obs_date, source_id)").fetchone()[0]
        before = con.execute("SELECT count(*) FROM price_bars WHERE obs_date=? AND source_id=?",
                             [obs_date, source_id]).fetchone()[0]
        con.execute(f"""INSERT INTO price_bars
            SELECT s.* REPLACE (CASE WHEN list_contains(?, {keyexpr}) THEN 'flagged' ELSE 'validated' END AS quality_status)
            FROM cm_stg s ANTI JOIN price_bars p USING (instrument_id, obs_date, source_id)
            WHERE NOT list_contains(?, {keyexpr})""", [flagged, bad])
        con.execute(f"""INSERT INTO cm_bar_extras
            SELECT c.instrument_id, ?::DATE, ?, c.symbol, c.series, c.isin, c.prev_close, c.last_price, c.trades
            FROM cm_cls c WHERE c.asset_class IS NOT NULL
              AND NOT list_contains(?, c.instrument_id || '|' || CAST(?::DATE AS VARCHAR) || '|' || ?)
              AND NOT EXISTS (SELECT 1 FROM cm_bar_extras e WHERE e.instrument_id = c.instrument_id
                              AND e.obs_date = ? AND e.source_id = ?)""",
                    [obs_date, source_id, bad, obs_date, source_id, obs_date, source_id])
        counts["rows_inserted"] = con.execute("SELECT count(*) FROM price_bars WHERE obs_date=? AND source_id=?",
                                              [obs_date, source_id]).fetchone()[0] - before
        counts["quarantined"] = len(bad)
        save_issues(con, issues, run_id)
        by = Counter(i.check for i in issues if i.severity == "error")
        _ledger(con, file_id, run_id, "loaded", counts,
                f"skipped {sum(skipped.values())} rows of excluded series {dict(sorted(skipped.items()))}"
                + (f"; quarantined {len(bad)} {dict(by)}" if bad else "")
                + (f"; {len(flagged)} flagged" if flagged else ""))
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return {"file_id": file_id, "status": "loaded", "source_id": source_id, "skipped": skipped, **counts}


def pending_files(con) -> list[str]:
    return [r[0] for r in con.execute("""
        SELECT f.file_id FROM raw_files f
        LEFT JOIN (SELECT file_id, max(target_date) AS t FROM fetch_events GROUP BY 1) e USING (file_id)
        WHERE f.source_id IN ('nse_cm_bhavcopy', 'nse_cm_bhavcopy_legacy')
          AND NOT EXISTS (SELECT 1 FROM file_loads l WHERE l.raw_file_id = f.file_id AND l.loader = ? AND l.loader_version = ?)
        ORDER BY e.t NULLS LAST, f.source_id""", [LOADER, VERSION]).fetchall()]


def refresh_symbols(con) -> None:
    """instruments.source_symbol/name follow the most recent bhavcopy day (metadata only)."""
    con.execute("""UPDATE instruments i SET source_symbol = l.symbol
                   FROM (SELECT instrument_id, arg_max(symbol, obs_date) AS symbol FROM cm_bar_extras GROUP BY 1) l
                   WHERE i.instrument_id = l.instrument_id AND i.source_symbol <> l.symbol""")


def load_pending(settings: Settings, con, run_id=None) -> list[dict]:
    out = [load_file(settings, con, fid, run_id) for fid in pending_files(con)]
    if out:
        refresh_symbols(con)
    return out
