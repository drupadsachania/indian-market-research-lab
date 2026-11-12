"""NSE F&O UDiFF bhavcopy -> fo_bars (slim subset, settings.yaml `fo_slim`).

Keeps: all futures (IDF, STF); index options (IDO) on the configured underlyings, in the N nearest
expiries for that day, with strikes within ±band of the underlying price. Everything else is skipped
and counted (raw files stay complete). File-level problems reject the file; bad rows are quarantined.
Research only: nothing here evaluates or suggests trades."""
from __future__ import annotations

import shutil
import tempfile
import zipfile
from collections import Counter

import duckdb

from imrl.config import Settings, load_yaml, utc_now
from imrl.storage import raw_path
from imrl.validation import Issue, save_issues

LOADER, VERSION, SOURCE_ID = "nse_fo", "1", "nse_fo_bhavcopy"
REQUIRED = ["TradDt", "FinInstrmTp", "TckrSymb", "XpryDt", "StrkPric", "OptnTp", "OpnPric", "HghPric", "LwPric",
            "ClsPric", "SttlmPric", "UndrlygPric", "OpnIntrst", "ChngInOpnIntrst", "TtlTradgVol", "TtlTrfVal",
            "TtlNbOfTxsExctd", "NewBrdLotQty"]


def slim_config(settings: Settings) -> dict:
    cfg = load_yaml(settings.config_dir / "settings.yaml")["fo_slim"]
    return {"underlyings": [str(u) for u in cfg["option_underlyings"]], "n": int(cfg["nearest_expiries"]),
            "band": float(cfg["strike_band"])}


def _ledger(con, file_id, run_id, status, c, detail):
    con.execute("INSERT OR REPLACE INTO file_loads VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [file_id, LOADER, VERSION, status, c.get("obs_date"), c.get("rows_in_file"), c.get("rows_mapped"),
                 c.get("rows_inserted", 0), c.get("rows_existing", 0), detail, run_id, utc_now()])


def _reject(con, file_id, run_id, issues, counts, detail):
    save_issues(con, issues, run_id)
    _ledger(con, file_id, run_id, "rejected", counts, detail)
    return {"file_id": file_id, "status": "rejected", "detail": detail, **counts}


def load_file(settings: Settings, con: duckdb.DuckDBPyConnection, file_id: str, run_id=None) -> dict:
    cfg = slim_config(settings)
    retrieved, = con.execute("SELECT retrieved_at_utc FROM raw_files WHERE file_id=?", [file_id]).fetchone()
    target = con.execute("SELECT max(target_date) FROM fetch_events WHERE file_id=? AND outcome='archived'",
                         [file_id]).fetchone()[0]
    counts: dict = {}
    tmp = tempfile.mkdtemp(dir=settings.processed_dir)
    try:
        with zipfile.ZipFile(raw_path(settings, con, file_id)) as z:
            members = [m for m in z.namelist() if m.lower().endswith(".csv")]
            if len(members) != 1:
                return _reject(con, file_id, run_id, [Issue("source_schema", LOADER, "error", file_id, f"zip {members}")],
                               counts, "unexpected zip contents")
            path = z.extract(members[0], tmp).replace("\\", "/")
        con.execute(f"CREATE OR REPLACE TEMP TABLE fo_raw AS SELECT * FROM read_csv('{path}', header=true, all_varchar=true)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    cols = {r[0] for r in con.execute("DESCRIBE fo_raw").fetchall()}
    if missing := [c for c in REQUIRED if c not in cols]:
        return _reject(con, file_id, run_id, [Issue("source_schema", LOADER, "error", file_id, f"missing {missing}")],
                       counts, f"source columns missing: {missing}")
    counts["rows_in_file"] = con.execute("SELECT count(*) FROM fo_raw").fetchone()[0]
    dates = [r[0] for r in con.execute("SELECT DISTINCT try_strptime(trim(TradDt), '%Y-%m-%d')::DATE FROM fo_raw").fetchall()]
    if len(dates) != 1 or dates[0] is None:
        return _reject(con, file_id, run_id, [Issue("file_date", LOADER, "error", file_id, f"{dates}")], counts, "bad dates")
    obs_date = counts["obs_date"] = dates[0]
    if target is not None and obs_date != target:
        return _reject(con, file_id, run_id, [Issue("file_date_mismatch", LOADER, "error", file_id,
                       f"file dated {obs_date}, requested {target}")], counts, f"file dated {obs_date}, requested {target}")

    d = lambda c: f"TRY_CAST(NULLIF(trim({c}), '') AS DOUBLE)"   # noqa: E731
    b = lambda c: f"TRY_CAST(TRY_CAST(NULLIF(trim({c}), '') AS DOUBLE) AS BIGINT)"   # noqa: E731
    con.execute(f"""CREATE OR REPLACE TEMP TABLE fo_typed AS
        SELECT trim(FinInstrmTp) AS t, trim(TckrSymb) AS u, TRY_CAST(trim(XpryDt) AS DATE) AS expiry,
               {d('StrkPric')} AS strike, NULLIF(trim(OptnTp), '') AS ot,
               {d('OpnPric')} AS open, {d('HghPric')} AS high, {d('LwPric')} AS low, {d('ClsPric')} AS close,
               {d('SttlmPric')} AS settle, {d('UndrlygPric')} AS uprice, {b('OpnIntrst')} AS oi,
               {b('ChngInOpnIntrst')} AS doi, {b('TtlTradgVol')} AS vol, {d('TtlTrfVal')} AS turnover,
               {b('TtlNbOfTxsExctd')} AS trades, {b('NewBrdLotQty')} AS lot
        FROM fo_raw""")
    con.execute("""CREATE OR REPLACE TEMP TABLE fo_keep AS
        WITH ranked AS (SELECT u, expiry, dense_rank() OVER (PARTITION BY u ORDER BY expiry) AS r
                        FROM (SELECT DISTINCT u, expiry FROM fo_typed WHERE t = 'IDO'))
        SELECT f.*, CASE WHEN f.t IN ('IDF','STF') THEN 'future'
                         WHEN f.t = 'IDO' AND list_contains(?, f.u) AND r.r <= ? AND f.uprice > 0
                              AND abs(f.strike / f.uprice - 1) <= ? THEN 'option' END AS keep,
               CASE WHEN f.t IN ('IDF','STF') THEN NULL WHEN f.t = 'IDO' AND NOT list_contains(?, f.u) THEN 'other underlying'
                    WHEN f.t = 'IDO' AND r.r > ? THEN 'far expiry' WHEN f.t = 'IDO' THEN 'outside strike band'
                    ELSE 'type ' || f.t END AS why_not
        FROM fo_typed f LEFT JOIN ranked r ON r.u = f.u AND r.expiry = f.expiry AND f.t = 'IDO'""",
                [cfg["underlyings"], cfg["n"], cfg["band"], cfg["underlyings"], cfg["n"]])
    skipped = dict(con.execute("SELECT why_not, count(*) FROM fo_keep WHERE keep IS NULL GROUP BY 1").fetchall())
    counts["rows_mapped"] = con.execute("SELECT count(*) FROM fo_keep WHERE keep IS NOT NULL").fetchone()[0]
    con.execute("""CREATE OR REPLACE TEMP TABLE fo_stg AS
        SELECT t || ':' || u || ':' || CAST(expiry AS VARCHAR) || ':' || coalesce(CAST(strike AS VARCHAR), '-') || ':'
                 || coalesce(ot, 'FUT') AS contract_id, *
        FROM fo_keep WHERE keep IS NOT NULL""")

    issues = []
    for k, why in con.execute("""SELECT contract_id, CASE
            WHEN expiry IS NULL OR expiry < ? THEN 'expiry before trade date'
            WHEN oi < 0 THEN 'negative open interest'
            WHEN settle IS NULL OR settle <= 0 THEN 'missing or non-positive settlement price'
            WHEN keep = 'option' AND (strike IS NULL OR strike <= 0 OR ot NOT IN ('CE','PE')) THEN 'bad option terms'
            WHEN high < low THEN 'high < low' END AS why
        FROM fo_stg WHERE why IS NOT NULL""", [obs_date]).fetchall():
        issues.append(Issue("fo_row_invalid", "fo_bars", "error", f"{k}|{obs_date}", why))
    for k, n in con.execute("SELECT contract_id, count(*) FROM fo_stg GROUP BY 1 HAVING count(*) > 1").fetchall():
        issues.append(Issue("duplicate_key", "fo_bars", "error", f"{k}|{obs_date}", f"{n} rows"))
    same = " AND ".join(f"p.{a} IS NOT DISTINCT FROM s.{b_}" for a, b_ in
                        (("settle", "settle"), ("close", "close"), ("open_interest", "oi"), ("volume", "vol")))
    for (k,) in con.execute(f"""SELECT s.contract_id FROM fo_stg s JOIN fo_bars p
                                ON p.contract_id = s.contract_id AND p.obs_date = ? AND p.source_id = ?
                                WHERE NOT ({same})""", [obs_date, SOURCE_ID]).fetchall():
        issues.append(Issue("conflicting_revision", "fo_bars", "error", f"{k}|{obs_date}", "stored values differ"))
    bad = sorted({i.record_key.rsplit("|", 1)[0] for i in issues})

    con.execute("BEGIN")
    try:
        counts["rows_existing"] = con.execute("SELECT count(*) FROM fo_stg s JOIN fo_bars p ON p.contract_id = s.contract_id "
                                              "AND p.obs_date = ? AND p.source_id = ?", [obs_date, SOURCE_ID]).fetchone()[0]
        before = con.execute("SELECT count(*) FROM fo_bars WHERE obs_date=?", [obs_date]).fetchone()[0]
        con.execute("""INSERT INTO fo_bars
            SELECT contract_id, ?::DATE, ?, t, u, expiry, strike, ot, open, high, low, close, settle, uprice,
                   oi, doi, vol, turnover, trades, lot, ?::TIMESTAMP, 'validated', ?, ?
            FROM fo_stg s WHERE NOT list_contains(?, s.contract_id)
              AND NOT EXISTS (SELECT 1 FROM fo_bars p WHERE p.contract_id = s.contract_id
                              AND p.obs_date = ? AND p.source_id = ?)""",
                    [obs_date, SOURCE_ID, retrieved, file_id, settings.processing_version, bad, obs_date, SOURCE_ID])
        counts["rows_inserted"] = con.execute("SELECT count(*) FROM fo_bars WHERE obs_date=?", [obs_date]).fetchone()[0] - before
        counts["quarantined"] = len(bad)
        save_issues(con, issues, run_id)
        _ledger(con, file_id, run_id, "loaded", counts, f"skipped {dict(sorted(skipped.items()))}"
                + (f"; quarantined {len(bad)} {dict(Counter(i.detail for i in issues))}" if bad else ""))
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return {"file_id": file_id, "status": "loaded", "skipped": skipped, **counts}


def pending_files(con) -> list[str]:
    return [r[0] for r in con.execute("""
        SELECT f.file_id FROM raw_files f
        LEFT JOIN (SELECT file_id, max(target_date) AS t FROM fetch_events GROUP BY 1) e USING (file_id)
        WHERE f.source_id = ? AND NOT EXISTS (SELECT 1 FROM file_loads l WHERE l.raw_file_id = f.file_id
                                             AND l.loader = ? AND l.loader_version = ?)
        ORDER BY e.t NULLS LAST""", [SOURCE_ID, LOADER, VERSION]).fetchall()]


def load_pending(settings: Settings, con, run_id=None) -> list[dict]:
    return [load_file(settings, con, fid, run_id) for fid in pending_files(con)]
