"""NSE daily index closes (ind_close_all_DDMMYYYY.csv) -> price_bars.

Per file: check the source columns -> parse with DuckDB -> check the file date against the
requested date -> map index names through the instrument master -> validate (row checks plus
day-over-day returns against the previous stored bar) -> refuse conflicting revisions -> insert.
Any error rejects the WHOLE file; nothing is partially loaded. Results go to `file_loads`.

Units: price fields are index points. `volume` is shares traded in index constituents.
`turnover` is converted from NSE's Rs crore to rupees (x 1e7).
"""
from __future__ import annotations

from collections import Counter

import duckdb

from imrl.config import Settings, utc_now
from imrl.storage import raw_path
from imrl.validation import Issue, check_price_bars, save_issues

LOADER = "nse_index_close"
VERSION = "3"  # v2: month-first dates accepted only when equal to the request; v3: re-run for added instruments
SOURCE_ID = "nse_index_close"
REQUIRED_COLUMNS = ["Index Name", "Index Date", "Open Index Value", "High Index Value",
                    "Low Index Value", "Closing Index Value", "Volume", "Turnover (Rs. Cr.)"]
VALUE_COLS = ["open", "high", "low", "close", "volume", "turnover"]
VALUATION_COLS = [("P/E", "PE", "ratio"), ("P/B", "PB", "ratio"), ("Div Yield", "DIV_YIELD", "pct")]


def _num(col: str) -> str:
    # NSE writes '-' for not-applicable values (e.g. India VIX volume) -> NULL
    return f"TRY_CAST(NULLIF(trim(r.\"{col}\"), '-') AS DOUBLE)"


def _insert_valuations(con: duckdb.DuckDBPyConnection, table: str, cols: list[str],
                       obs_date, retrieved, file_id: str, processing_version: str) -> None:
    parts = []
    for csv_col, suffix, unit in VALUATION_COLS:
        if csv_col in cols:
            val_expr = _num(csv_col)
            parts.append(f"""
                SELECT i.instrument_id || ':{suffix}' AS series_id,
                       m.obs_date, m.obs_date AS vintage,
                       {val_expr} AS value, '{unit}' AS unit,
                       '{SOURCE_ID}' AS source_id, 'daily' AS frequency,
                       NULL::TIMESTAMP AS published_at_utc,
                       m.retrieved_at_utc, 'validated' AS quality_status,
                       m.raw_file_id, m.processing_version
                FROM {table} r
                CROSS JOIN meta m
                JOIN instruments i ON i.source_id = '{SOURCE_ID}' AND i.source_symbol = trim(r."Index Name")
                WHERE {val_expr} IS NOT NULL""")
    if not parts:
        return
    sql = (
        "INSERT OR IGNORE INTO observations "
        "WITH meta AS (SELECT ?::DATE AS obs_date, ?::TIMESTAMP AS retrieved_at_utc, "
        "? AS raw_file_id, ? AS processing_version) "
        + " UNION ALL ".join(parts)
    )
    con.execute(sql, [obs_date, retrieved, file_id, processing_version])


def _reject(con, file_id, run_id, issues, counts, detail):
    save_issues(con, issues, run_id)
    _ledger(con, file_id, run_id, "rejected", counts, detail)
    return {"file_id": file_id, "status": "rejected", "detail": detail, **counts}


def _ledger(con, file_id, run_id, status, c, detail):
    con.execute("INSERT OR REPLACE INTO file_loads VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [file_id, LOADER, VERSION, status, c.get("obs_date"), c.get("rows_in_file"),
                 c.get("rows_mapped"), c.get("rows_inserted", 0), c.get("rows_existing", 0), detail,
                 run_id, utc_now()])


def load_file(settings: Settings, con: duckdb.DuckDBPyConnection, file_id: str,
              run_id: str | None = None) -> dict:
    path = raw_path(settings, con, file_id).as_posix()
    retrieved, = con.execute("SELECT retrieved_at_utc FROM raw_files WHERE file_id = ?", [file_id]).fetchone()
    target = con.execute("SELECT max(target_date) FROM fetch_events WHERE file_id = ? AND outcome = 'archived'",
                         [file_id]).fetchone()[0]
    counts: dict = {}

    con.execute(f"CREATE OR REPLACE TEMP TABLE nic_raw AS "
                f"SELECT * FROM read_csv('{path}', header = true, all_varchar = true)")
    cols = [r[0] for r in con.execute("DESCRIBE nic_raw").fetchall()]
    missing = [c for c in REQUIRED_COLUMNS if c not in cols]
    if missing:
        return _reject(con, file_id, run_id, [Issue("source_schema", LOADER, "error", file_id,
                       f"missing columns {missing}")], counts, f"source columns missing: {missing}")
    counts["rows_in_file"] = con.execute("SELECT count(*) FROM nic_raw").fetchone()[0]

    dates = [r[0] for r in con.execute(
        "SELECT DISTINCT try_strptime(\"Index Date\", '%d-%m-%Y')::DATE FROM nic_raw").fetchall()]
    if len(dates) != 1 or dates[0] is None:
        return _reject(con, file_id, run_id, [Issue("file_date", LOADER, "error", file_id,
                       f"expected one parseable date, found {dates}")], counts, "bad or mixed dates")
    obs_date = counts["obs_date"] = dates[0]
    file_issues: list[Issue] = []
    if target is not None and obs_date != target:
        # Observed in NSE's own archive (6, 10 and 11 Apr 2023): a few files write the date
        # month-first. Accept ONLY when the month-first reading equals the requested date
        # (two independent pieces of evidence agree), and record it.
        swapped = [r[0] for r in con.execute(
            "SELECT DISTINCT try_strptime(\"Index Date\", '%m-%d-%Y')::DATE FROM nic_raw").fetchall()]
        if swapped == [target]:
            file_issues.append(Issue("source_date_format", LOADER, "warning", file_id,
                                     f"Index Date written month-first (MM-DD-YYYY); read as requested {target}"))
            obs_date = counts["obs_date"] = target
        else:
            return _reject(con, file_id, run_id, [Issue("file_date_mismatch", LOADER, "error", file_id,
                           f"file is dated {obs_date} but {target} was requested")], counts,
                           f"file dated {obs_date}, requested {target}")

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE nic_stg AS
        SELECT i.instrument_id, ?::DATE AS obs_date,
               {_num('Open Index Value')} AS open, {_num('High Index Value')} AS high,
               {_num('Low Index Value')} AS low, {_num('Closing Index Value')} AS close,
               {_num('Volume')} AS volume, {_num('Turnover (Rs. Cr.)')} * 1e7 AS turnover,
               '{SOURCE_ID}' AS source_id, 'daily' AS frequency, NULL::TIMESTAMP AS published_at_utc,
               ?::TIMESTAMP AS retrieved_at_utc, 'unchecked' AS quality_status,
               ? AS raw_file_id, ? AS processing_version
        FROM nic_raw r
        JOIN instruments i ON i.source_id = '{SOURCE_ID}' AND i.source_symbol = trim(r."Index Name")
        """, [obs_date, retrieved, file_id, settings.processing_version])
    counts["rows_mapped"] = con.execute("SELECT count(*) FROM nic_stg").fetchone()[0]

    # Validate the new rows together with each instrument's previous stored bar, so the
    # day-over-day return check works across files. Only issues on the NEW rows count.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE nic_check AS
        SELECT * FROM nic_stg
        UNION ALL
        SELECT p.* FROM price_bars p JOIN nic_stg s USING (instrument_id, source_id)
        WHERE p.obs_date = (SELECT max(obs_date) FROM price_bars q
                            WHERE q.instrument_id = p.instrument_id AND q.source_id = p.source_id
                              AND q.obs_date < s.obs_date)""")
    new_keys = {f"{r[0]}|{r[1]}|{SOURCE_ID}" for r in
                con.execute("SELECT instrument_id, CAST(obs_date AS VARCHAR) FROM nic_stg").fetchall()}
    issues = [i for i in check_price_bars(con, "nic_check", settings) if i.record_key in new_keys]
    if any(i.severity == "error" for i in issues):
        n = Counter(i.check for i in issues if i.severity == "error")
        return _reject(con, file_id, run_id, issues, counts, f"validation errors: {dict(n)}")

    # Identical rows already stored are skipped. Different values for a stored key are a
    # conflicting revision: never overwrite, reject the file.
    same = " AND ".join(f"p.{c} IS NOT DISTINCT FROM s.{c}" for c in VALUE_COLS)
    conflicts = con.execute(f"""
        SELECT s.instrument_id FROM nic_stg s JOIN price_bars p USING (instrument_id, obs_date, source_id)
        WHERE NOT ({same}) ORDER BY 1""").fetchall()
    if conflicts:
        iss = [Issue("conflicting_revision", "price_bars", "error", f"{c[0]}|{obs_date}|{SOURCE_ID}",
                     "stored values differ from this file; not overwritten") for c in conflicts]
        return _reject(con, file_id, run_id, iss, counts, f"{len(conflicts)} conflicting stored rows")

    flagged = {i.record_key for i in issues}
    con.execute("BEGIN")
    try:
        counts["rows_existing"] = con.execute("""
            SELECT count(*) FROM nic_stg s JOIN price_bars p USING (instrument_id, obs_date, source_id)""").fetchone()[0]
        con.execute(f"""
            INSERT INTO price_bars
            SELECT s.* REPLACE (CASE WHEN list_contains(?, s.instrument_id || '|' || CAST(s.obs_date AS VARCHAR)
                                                         || '|' || s.source_id)
                                     THEN 'flagged' ELSE 'validated' END AS quality_status)
            FROM nic_stg s ANTI JOIN price_bars p USING (instrument_id, obs_date, source_id)""",
                    [sorted(flagged)])
        _insert_valuations(con, "nic_raw", cols, obs_date, retrieved, file_id, settings.processing_version)
        counts["rows_inserted"] = counts["rows_mapped"] - counts["rows_existing"]
        save_issues(con, issues + file_issues, run_id)
        _ledger(con, file_id, run_id, "loaded", counts,
                f"{counts['rows_in_file'] - counts['rows_mapped']} index rows not in instrument master"
                + (f"; {len(issues)} row warnings" if issues else "")
                + "".join(f"; {i.check}" for i in file_issues))
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return {"file_id": file_id, "status": "loaded", **counts}


def pending_files(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Archived files of this source that this loader version hasn't processed, oldest first."""
    return [r[0] for r in con.execute("""
        SELECT f.file_id FROM raw_files f
        LEFT JOIN (SELECT file_id, max(target_date) AS target_date FROM fetch_events GROUP BY 1) e USING (file_id)
        WHERE f.source_id = ? AND NOT EXISTS (
            SELECT 1 FROM file_loads l WHERE l.raw_file_id = f.file_id AND l.loader = ? AND l.loader_version = ?)
        ORDER BY e.target_date NULLS LAST, f.retrieved_at_utc""", [SOURCE_ID, LOADER, VERSION]).fetchall()]


def load_pending(settings: Settings, con: duckdb.DuckDBPyConnection, run_id: str | None = None) -> list[dict]:
    return [load_file(settings, con, fid, run_id) for fid in pending_files(con)]


def backfill_valuations(settings: Settings, con: duckdb.DuckDBPyConnection) -> int:
    """Idempotently populate observations (P/E, P/B, Div Yield) for already-loaded nse_index_close files."""
    pending = con.execute("""
        SELECT r.file_id,
               max(l.obs_date) AS obs_date,
               e.target_date,
               r.retrieved_at_utc
        FROM raw_files r
        JOIN file_loads l ON l.raw_file_id = r.file_id AND l.loader = ? AND l.status = 'loaded'
        LEFT JOIN (SELECT file_id, max(target_date) AS target_date
                   FROM fetch_events WHERE outcome = 'archived' GROUP BY 1) e
          ON e.file_id = r.file_id
        WHERE r.source_id = ?
          AND coalesce(l.obs_date, e.target_date) IS NOT NULL
          AND coalesce(l.obs_date, e.target_date) NOT IN (
              SELECT DISTINCT obs_date FROM observations WHERE source_id = ?
          )
        GROUP BY r.file_id, e.target_date, r.retrieved_at_utc
        ORDER BY coalesce(max(l.obs_date), e.target_date)
    """, [LOADER, SOURCE_ID, SOURCE_ID]).fetchall()
    if not pending:
        return 0
    before = con.execute("SELECT count(*) FROM observations WHERE source_id = ?", [SOURCE_ID]).fetchone()[0]
    for file_id, obs_date, target_date, retrieved in pending:
        path = raw_path(settings, con, file_id).as_posix()
        con.execute(f"CREATE OR REPLACE TEMP TABLE nic_bf AS "
                    f"SELECT * FROM read_csv('{path}', header = true, all_varchar = true)")
        cols = [r[0] for r in con.execute("DESCRIBE nic_bf").fetchall()]
        if not any(c in cols for c, _, _ in VALUATION_COLS):
            continue
        if obs_date is None:
            dates = [r[0] for r in con.execute(
                "SELECT DISTINCT try_strptime(\"Index Date\", '%d-%m-%Y')::DATE FROM nic_bf").fetchall()]
            obs_date = dates[0] if len(dates) == 1 else None
            if target_date is not None and obs_date != target_date:
                swapped = [r[0] for r in con.execute(
                    "SELECT DISTINCT try_strptime(\"Index Date\", '%m-%d-%Y')::DATE FROM nic_bf").fetchall()]
                if swapped == [target_date]:
                    obs_date = target_date
        if obs_date is None:
            continue
        _insert_valuations(con, "nic_bf", cols, obs_date, retrieved, file_id, settings.processing_version)
    after = con.execute("SELECT count(*) FROM observations WHERE source_id = ?", [SOURCE_ID]).fetchone()[0]
    return after - before
