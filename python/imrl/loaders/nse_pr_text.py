"""NSE daily PR archive text & price-band loader (Roughness v1 spec §2).

Reads `an*.txt` (announcements), `bm*.txt` (board meetings), and `bh*.csv` (price-band hits)
from already-archived `nse_pr_archive` ZIP files into:
  - `pr_announcements`
  - `board_meetings`
  - `price_band_hits`
  - `pr_file_status`
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from bisect import bisect_right
from datetime import date, datetime, time, timedelta
from typing import Any

import duckdb

from imrl.config import Settings, load_yaml, utc_now
from imrl.loaders.nse_pr import EQUITY_SERIES, SOURCE, file_date, parse_date
from imrl.storage import raw_path

LOADER, VERSION = "nse_pr_text", "1"

_AN_REC = re.compile(r"^\s*\S.*?\s+([A-Z0-9&\-]{1,20})\s*:\s*(.*)$")
_BM_REC = re.compile(
    r"^\s*\S.*?\s+([A-Z0-9&\-]{1,20})\s*:\s*(\d{1,2}-[A-Za-z]{3}-\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\s*:\s*(.*)$"
)
_SERIES_PRIO = {s: i for i, s in enumerate(EQUITY_SERIES)}

_BM_TYPES = ["DATE", "VARCHAR", "DATE", "VARCHAR", "VARCHAR", "VARCHAR", "BOOLEAN", "VARCHAR", "VARCHAR"]
_AN_TYPES = ["DATE", "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "BOOLEAN", "VARCHAR", "VARCHAR"]
_BH_TYPES = ["DATE", "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR"]
_STATUS_TYPES = ["DATE", "VARCHAR", "TIMESTAMP", "INTEGER", "BIGINT", "VARCHAR", "VARCHAR", "VARCHAR"]


def _hash32(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def _member(z: zipfile.ZipFile, prefix: str, ext: str) -> zipfile.ZipInfo | None:
    p, e = prefix.lower(), ext.lower()
    for info in z.infolist():
        fn = info.filename.lower()
        if fn.startswith(p) and fn.endswith(e):
            return info
    return None


def _classify_announcement(text: str, nse_subjects: list[dict[str, Any]]) -> tuple[str, bool]:
    head = text[:160].lower()
    for rule in nse_subjects:
        if rule["match"] in head:
            return str(rule["sub"]), bool(rule["routine"])
    return "other", False


def parse_announcements(text: str, nse_subjects: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, int]:
    """Parse An*.txt -> (records, total_nonempty_lines, unplaced_lines). Drops nav_declaration."""
    records: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    total_lines = 0
    unplaced = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        up = line.upper()
        if up.startswith("COMPANY NAME") and "SYMBOL" in up and "ANNOUNCEMENTS" in up:
            continue
        total_lines += 1
        m = _AN_REC.match(raw_line)
        if m and any("A" <= ch <= "Z" for ch in m.group(1)):
            if cur is not None:
                records.append(cur)
            cur = {"symbol": m.group(1).strip(), "text": m.group(2).strip()}
        elif cur is not None:
            cur["text"] = f"{cur['text']} {line}".strip()
        else:
            unplaced += 1

    if cur is not None:
        records.append(cur)

    out: list[dict[str, Any]] = []
    for rec in records:
        txt = rec["text"]
        if not txt:
            continue
        sub, routine = _classify_announcement(txt, nse_subjects)
        if sub == "nav_declaration":
            continue
        out.append({
            "symbol": rec["symbol"],
            "text": txt,
            "text_hash": _hash32(txt),
            "subcategory": sub,
            "is_routine": routine,
        })
    return out, total_lines, unplaced


def parse_board_meetings(text: str) -> tuple[list[dict[str, Any]], int, int]:
    """Parse Bm*.txt -> (records, total_nonempty_lines, unplaced_lines)."""
    records: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    total_lines = 0
    unplaced = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        up = line.upper()
        if up.startswith("COMPANY NAME") and "BM DATE" in up:
            continue
        total_lines += 1
        m = _BM_REC.match(raw_line)
        if m and any("A" <= ch <= "Z" for ch in m.group(1)):
            mdate = parse_date(m.group(2))
            if mdate is not None:
                if cur is not None:
                    records.append(cur)
                cur = {"symbol": m.group(1).strip(), "meeting_date": mdate, "purpose_text": m.group(3).strip()}
                continue
        if cur is not None:
            cur["purpose_text"] = f"{cur['purpose_text']} {line}".strip()
        else:
            unplaced += 1

    if cur is not None:
        records.append(cur)

    out: list[dict[str, Any]] = []
    for rec in records:
        ptxt = rec["purpose_text"]
        if not ptxt:
            continue
        out.append({
            "symbol": rec["symbol"],
            "meeting_date": rec["meeting_date"],
            "purpose_text": ptxt,
            "purpose_hash": _hash32(ptxt),
            "is_results": "result" in ptxt.lower(),
        })
    return out, total_lines, unplaced


def parse_price_band_hits(text: str) -> list[dict[str, Any]]:
    """Parse bh*.csv -> list of {symbol, series, side}."""
    out: list[dict[str, Any]] = []
    for r in csv.DictReader(io.StringIO(text)):
        clean = {k.strip().upper(): (v or "").strip() for k, v in r.items() if k}
        sym = clean.get("SYMBOL", "")
        ser = clean.get("SERIES", "")
        side = clean.get("HIGH/LOW", "")
        if sym and ser and side:
            out.append({"symbol": sym, "series": ser, "side": side})
    return out


def _bulk(con: duckdb.DuckDBPyConnection, table: str, rows: list[list], types: list[str]) -> int:
    if not rows:
        return 0
    cols = list(zip(*rows))
    before = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    sel = ", ".join(f"unnest(?::{t}[])" for t in types)
    con.execute(f"INSERT OR IGNORE INTO {table} SELECT DISTINCT * FROM (SELECT {sel})", [list(c) for c in cols])
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] - before


def _next_session_cutoff(fdate: date, sessions: list[date]) -> datetime:
    idx = bisect_right(sessions, fdate)
    if idx < len(sessions):
        nxt = sessions[idx]
    else:
        nxt = fdate + timedelta(days=1)
        while nxt.isoweekday() > 5:
            nxt += timedelta(days=1)
    return datetime.combine(nxt, time(9, 0, 0))


def _load_symbol_map(con: duckdb.DuckDBPyConnection, fdate: date) -> dict[str, str]:
    rows = con.execute(
        """SELECT symbol, series, instrument_id
           FROM cm_bar_extras
           WHERE obs_date = ? AND series IN ('EQ','BE','BZ','SM','ST','SZ')""",
        [fdate],
    ).fetchall()
    best: dict[str, tuple[int, str]] = {}
    for sym, ser, iid in rows:
        prio = _SERIES_PRIO.get(ser, 99)
        if sym not in best or prio < best[sym][0]:
            best[sym] = (prio, iid)
    return {sym: iid for sym, (_, iid) in best.items()}


def refresh_thin_status(con: duckdb.DuckDBPyConnection) -> int:
    """Flag `an` files whose byte size is < 35% of the previous 250-session median (§2.4)."""
    con.execute(
        """CREATE OR REPLACE TEMP TABLE _an_thin AS
           WITH w AS (
               SELECT file_date,
                      bytes,
                      status,
                      count(*) OVER (
                          ORDER BY file_date ROWS BETWEEN 250 PRECEDING AND 1 PRECEDING
                      ) AS prev_n,
                      median(bytes) OVER (
                          ORDER BY file_date ROWS BETWEEN 250 PRECEDING AND 1 PRECEDING
                      ) AS prev_med
               FROM pr_file_status
               WHERE member = 'an' AND status IN ('loaded', 'thin')
           )
           SELECT file_date,
                  CASE WHEN prev_n >= 20 AND bytes < 0.35 * prev_med THEN 'thin' ELSE 'loaded' END AS new_status
           FROM w"""
    )
    con.execute(
        """UPDATE pr_file_status s
           SET status = t.new_status
           FROM _an_thin t
           WHERE s.file_date = t.file_date AND s.member = 'an' AND s.status != t.new_status"""
    )
    return con.execute("SELECT count(*) FROM pr_file_status WHERE member = 'an' AND status = 'thin'").fetchone()[0]


def _ledger(con: duckdb.DuckDBPyConnection, file_id: str, run_id, status: str, c: dict, detail: str) -> None:
    con.execute(
        "INSERT OR REPLACE INTO file_loads VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        [file_id, LOADER, VERSION, status, None, c.get("rows_in_file"), c.get("rows_mapped"),
         c.get("rows_inserted", 0), c.get("rows_existing", 0), detail, run_id, utc_now()],
    )


def load_file(
    settings: Settings,
    con: duckdb.DuckDBPyConnection,
    file_id: str,
    run_id=None,
    *,
    nse_subjects: list[dict[str, Any]] | None = None,
    sessions: list[date] | None = None,
    sym_map: dict[str, str] | None = None,
    skip_thin_refresh: bool = False,
) -> dict[str, Any]:
    name = con.execute("SELECT original_name FROM raw_files WHERE file_id = ?", [file_id]).fetchone()[0]
    fdate = file_date(name)
    try:
        z = zipfile.ZipFile(raw_path(settings, con, file_id))
    except zipfile.BadZipFile as e:
        _ledger(con, file_id, run_id, "rejected", {}, f"bad zip: {e}")
        return {"file_id": file_id, "status": "rejected", "detail": str(e)}

    if nse_subjects is None:
        nse_subjects = load_yaml(settings.config_dir / "events.yaml")["nse_subjects"]
    if sessions is None:
        sessions = [r[0] for r in con.execute(
            "SELECT DISTINCT obs_date FROM price_bars WHERE instrument_id = 'NSE_IDX:NIFTY_50' ORDER BY 1"
        ).fetchall()]
    if sym_map is None:
        sym_map = _load_symbol_map(con, fdate)

    cutoff = _next_session_cutoff(fdate, sessions)
    bm_rows, an_rows, bh_rows, st_rows = [], [], [], []
    unplaced_total, lines_total = 0, 0

    for member, prefix, ext in (("an", "an", ".txt"), ("bm", "bm", ".txt"), ("bh", "bh", ".csv")):
        info = _member(z, prefix, ext)
        if info is None:
            st_rows.append([fdate, member, None, 0, 0, "missing", file_id, VERSION])
            continue
        gen_ist = datetime(*info.date_time)
        raw_bytes = z.read(info.filename)
        n_bytes = len(raw_bytes)
        if gen_ist > cutoff:
            st_rows.append([fdate, member, gen_ist, 0, n_bytes, "missing", file_id, VERSION])
            continue
        text = raw_bytes.decode("latin-1", errors="replace")
        if member == "an":
            recs, n_ln, n_unp = parse_announcements(text, nse_subjects)
            lines_total += n_ln
            unplaced_total += n_unp
            for r in recs:
                an_rows.append([
                    fdate, r["symbol"], r["text_hash"], sym_map.get(r["symbol"]),
                    r["text"], r["subcategory"], r["is_routine"], file_id, VERSION,
                ])
            status = "loaded" if recs else "empty"
            st_rows.append([fdate, "an", gen_ist, len(recs), n_bytes, status, file_id, VERSION])
        elif member == "bm":
            recs, n_ln, n_unp = parse_board_meetings(text)
            lines_total += n_ln
            unplaced_total += n_unp
            for r in recs:
                bm_rows.append([
                    fdate, r["symbol"], r["meeting_date"], r["purpose_hash"], sym_map.get(r["symbol"]),
                    r["purpose_text"], r["is_results"], file_id, VERSION,
                ])
            status = "loaded" if recs else "empty"
            st_rows.append([fdate, "bm", gen_ist, len(recs), n_bytes, status, file_id, VERSION])
        else:
            recs = parse_price_band_hits(text)
            for r in recs:
                bh_rows.append([fdate, r["symbol"], r["series"], r["side"], file_id, VERSION])
            status = "loaded" if recs else "empty"
            st_rows.append([fdate, "bh", gen_ist, len(recs), n_bytes, status, file_id, VERSION])

    inserted = (
        _bulk(con, "pr_announcements", an_rows, _AN_TYPES)
        + _bulk(con, "board_meetings", bm_rows, _BM_TYPES)
        + _bulk(con, "price_band_hits", bh_rows, _BH_TYPES)
        + _bulk(con, "pr_file_status", st_rows, _STATUS_TYPES)
    )
    if not skip_thin_refresh:
        refresh_thin_status(con)

    total_recs = len(an_rows) + len(bm_rows) + len(bh_rows)
    counts = {"rows_in_file": total_recs, "rows_mapped": total_recs, "rows_inserted": inserted}
    detail = f"an={len(an_rows)} bm={len(bm_rows)} bh={len(bh_rows)} unplaced={unplaced_total}/{lines_total}"
    _ledger(con, file_id, run_id, "loaded", counts, detail)
    return {
        "file_id": file_id,
        "file_date": fdate,
        "status": "loaded",
        "lines_total": lines_total,
        "unplaced_total": unplaced_total,
        **counts,
    }


def pending_files(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Query `raw_files` directly (never `fetch_events`, per Roughness spec F11)."""
    rows = con.execute(
        """SELECT f.file_id, f.original_name FROM raw_files f
           WHERE f.source_id = ?
             AND NOT EXISTS (
                 SELECT 1 FROM file_loads l
                 WHERE l.raw_file_id = f.file_id AND l.loader = ? AND l.loader_version = ?
             )""",
        [SOURCE, LOADER, VERSION],
    ).fetchall()
    parsed = []
    for fid, name in rows:
        try:
            parsed.append((file_date(name), fid))
        except ValueError:
            continue
    parsed.sort(key=lambda x: x[0])
    return [fid for _, fid in parsed]


def load_pending(settings: Settings, con: duckdb.DuckDBPyConnection, run_id=None) -> list[dict[str, Any]]:
    todo_rows = con.execute(
        """SELECT f.file_id, f.original_name, f.local_path FROM raw_files f
           WHERE f.source_id = ?
             AND NOT EXISTS (
                 SELECT 1 FROM file_loads l
                 WHERE l.raw_file_id = f.file_id AND l.loader = ? AND l.loader_version = ?
             )""",
        [SOURCE, LOADER, VERSION],
    ).fetchall()
    parsed = []
    for fid, name, rel_path in todo_rows:
        try:
            parsed.append((file_date(name), fid, name, rel_path))
        except ValueError:
            continue
    parsed.sort(key=lambda x: x[0])
    if not parsed:
        return []

    nse_subjects = load_yaml(settings.config_dir / "events.yaml")["nse_subjects"]
    sessions = [r[0] for r in con.execute(
        "SELECT DISTINCT obs_date FROM price_bars WHERE instrument_id = 'NSE_IDX:NIFTY_50' ORDER BY 1"
    ).fetchall()]
    all_syms = con.execute(
        """SELECT obs_date, symbol, series, instrument_id
           FROM cm_bar_extras
           WHERE series IN ('EQ','BE','BZ','SM','ST','SZ')"""
    ).fetchall()
    by_date: dict[date, dict[str, tuple[int, str]]] = {}
    for d, sym, ser, iid in all_syms:
        prio = _SERIES_PRIO.get(ser, 99)
        dm = by_date.setdefault(d, {})
        if sym not in dm or prio < dm[sym][0]:
            dm[sym] = (prio, iid)

    results: list[dict[str, Any]] = []
    yr_stats: dict[int, list[int]] = {}
    an_buf, bm_buf, bh_buf, st_buf, ledger_buf = [], [], [], [], []
    now = utc_now()

    def _flush() -> None:
        if not (an_buf or bm_buf or bh_buf or st_buf or ledger_buf):
            return
        con.execute("BEGIN")
        try:
            for tbl, rows, types in (
                ("pr_announcements", an_buf, _AN_TYPES),
                ("board_meetings", bm_buf, _BM_TYPES),
                ("price_band_hits", bh_buf, _BH_TYPES),
                ("pr_file_status", st_buf, _STATUS_TYPES),
            ):
                if rows:
                    cols = list(zip(*rows))
                    sel = ", ".join(f"unnest(?::{t}[])" for t in types)
                    con.execute(f"INSERT OR IGNORE INTO {tbl} SELECT DISTINCT * FROM (SELECT {sel})", [list(c) for c in cols])
            if ledger_buf:
                con.executemany("INSERT OR REPLACE INTO file_loads VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", ledger_buf)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        an_buf.clear()
        bm_buf.clear()
        bh_buf.clear()
        st_buf.clear()
        ledger_buf.clear()

    for idx, (fdate, fid, name, rel_path) in enumerate(parsed, 1):
        try:
            z = zipfile.ZipFile(settings.root / rel_path)
        except zipfile.BadZipFile as e:
            ledger_buf.append([fid, LOADER, VERSION, "rejected", None, 0, 0, 0, 0, f"bad zip: {e}", run_id, now])
            results.append({"file_id": fid, "status": "rejected", "detail": str(e)})
            continue

        smap = {sym: iid for sym, (_, iid) in by_date.get(fdate, {}).items()}
        cutoff = _next_session_cutoff(fdate, sessions)
        unplaced_total, lines_total = 0, 0
        c_an = c_bm = c_bh = 0

        for member, prefix, ext in (("an", "an", ".txt"), ("bm", "bm", ".txt"), ("bh", "bh", ".csv")):
            info = _member(z, prefix, ext)
            if info is None:
                st_buf.append([fdate, member, None, 0, 0, "missing", fid, VERSION])
                continue
            gen_ist = datetime(*info.date_time)
            raw_bytes = z.read(info.filename)
            n_bytes = len(raw_bytes)
            if gen_ist > cutoff:
                st_buf.append([fdate, member, gen_ist, 0, n_bytes, "missing", fid, VERSION])
                continue
            text = raw_bytes.decode("latin-1", errors="replace")
            if member == "an":
                recs, n_ln, n_unp = parse_announcements(text, nse_subjects)
                lines_total += n_ln
                unplaced_total += n_unp
                c_an = len(recs)
                for r in recs:
                    an_buf.append([
                        fdate, r["symbol"], r["text_hash"], smap.get(r["symbol"]),
                        r["text"], r["subcategory"], r["is_routine"], fid, VERSION,
                    ])
                st_buf.append([fdate, "an", gen_ist, c_an, n_bytes, "loaded" if recs else "empty", fid, VERSION])
            elif member == "bm":
                recs, n_ln, n_unp = parse_board_meetings(text)
                lines_total += n_ln
                unplaced_total += n_unp
                c_bm = len(recs)
                for r in recs:
                    bm_buf.append([
                        fdate, r["symbol"], r["meeting_date"], r["purpose_hash"], smap.get(r["symbol"]),
                        r["purpose_text"], r["is_results"], fid, VERSION,
                    ])
                st_buf.append([fdate, "bm", gen_ist, c_bm, n_bytes, "loaded" if recs else "empty", fid, VERSION])
            else:
                recs = parse_price_band_hits(text)
                c_bh = len(recs)
                for r in recs:
                    bh_buf.append([fdate, r["symbol"], r["series"], r["side"], fid, VERSION])
                st_buf.append([fdate, "bh", gen_ist, c_bh, n_bytes, "loaded" if recs else "empty", fid, VERSION])

        total_recs = c_an + c_bm + c_bh
        detail = f"an={c_an} bm={c_bm} bh={c_bh} unplaced={unplaced_total}/{lines_total}"
        ledger_buf.append([fid, LOADER, VERSION, "loaded", None, total_recs, total_recs, total_recs, 0, detail, run_id, now])
        results.append({
            "file_id": fid, "file_date": fdate, "status": "loaded",
            "lines_total": lines_total, "unplaced_total": unplaced_total,
            "rows_in_file": total_recs, "rows_mapped": total_recs, "rows_inserted": total_recs,
        })
        st = yr_stats.setdefault(fdate.year, [0, 0])
        st[0] += unplaced_total
        st[1] += lines_total

        if idx % 250 == 0:
            _flush()

    _flush()
    refresh_thin_status(con)
    for yr, (unp, tot) in sorted(yr_stats.items()):
        if tot > 0 and (unp / tot) > 0.001:
            raise RuntimeError(
                f"nse_pr_text parser unplaced line rate {unp}/{tot} ({unp/tot:.3%}) exceeds 0.1% in {yr}"
            )
    return results
