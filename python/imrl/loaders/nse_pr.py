"""NSE daily PR archive (PRddmmyy.zip) -> market_cap_daily and corporate_action_sightings.

* mcapddmmyyyy.csv: trade date, symbol, series, name, category, last trade date, face value, issue size,
  close, market cap. Numbers are space-padded. Absent before 2023-24.
* bcddmmyyyy.csv: SERIES, SYMBOL, SECURITY, RECORD_DT, BC_STRT_DT, BC_END_DT, EX_DT, ND_STRT_DT, ND_END_DT,
  PURPOSE. Dates are dd/mm/yyyy in older files and yyyy-mm-dd in newer ones.
* Dividends are parsed from PURPOSE ("INTDIV - RS 2 PER SH", "FIN DIV RS 3 + SPL DIV RS 2"): the sum of
  every rupee amount. Percentage-only dividends get amount NULL (kept, counted in the load report).
* `dividends(con)` resolves sightings to one dividend per (symbol, ex-date): the latest file's text wins."""
from __future__ import annotations

import csv
import io
import re
import zipfile
from datetime import date, datetime

import duckdb

from imrl.config import Settings, utc_now
from imrl.storage import raw_path

LOADER, VERSION = "nse_pr", "3"   # v2: abbreviations (DV, RGHTS, FVSPLT), "RS 7.50 & 86.50", missing ex-dates
                                  # v3: amounts without "RS" ("DIV-20 SPLDIV-15", "13.5 RS PER SH"), DI-RS, RGHT/RHTS, CNSLDATN
SOURCE = "nse_pr_archive"
EQUITY_SERIES = ("EQ", "BE", "BZ", "SM", "ST", "SZ")
_AMOUNT = re.compile(r"R[SE]\.?\s*([0-9]+(?:\.[0-9]+)?(?:\s*(?:&|\+|AND|,)\s*[0-9]+(?:\.[0-9]+)?)*)", re.I)
_NUM = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_DIV = re.compile(r"DIV|(?:INT|FIN|SP|SPL|FNL)DV|\bDV\b|DVD|\bDI\s*-\s*R", re.I)
_NOT_AMOUNT = re.compile(r"\d+\s*:\s*\d+|\d+(?:\.\d+)?\s*%|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}")   # ratios, percentages, dates


def _amounts(p: str) -> list[float]:
    """Rupee amounts in a dividend purpose. First the explicit form "RS 2" / "RE 0.50" (with "&"/"+"
    continuations); otherwise every bare number that is not a ratio, percentage or date
    ("DIV-20 SPLDIV-15", "13.5 RS PER SH", "RS PER 55 SH")."""
    explicit = [float(x) for grp in _AMOUNT.findall(p) for x in _NUM.findall(grp)]
    if explicit:
        return explicit
    return [float(x) for x in _NUM.findall(_NOT_AMOUNT.sub(" ", p))]


def parse_date(s: str | None) -> date | None:
    s = (s or "").strip()
    if not s or s == "-":
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d %b %Y", "%d-%b-%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s.title() if "%b" in fmt else s, fmt).date()
        except ValueError:
            continue
    return None


def _num(s: str | None) -> float | None:
    s = (s or "").strip().replace(",", "")
    try:
        return float(s) if s and s != "-" else None
    except ValueError:
        return None


def classify(purpose: str) -> tuple[str, float | None]:
    p = purpose.upper()
    if "INTEREST" in p or "REDEMPTION" in p:
        return "interest", None
    if any(k in p for k in ("SPLIT", "SPLT", "SUB-DIVISION", "SUBDIVISION", "FACE VALUE", "CNSLDATN", "CONSOLIDATION")):
        return "split", None                                   # splits and consolidations
    if re.search(r"\bR(?:IGHTS?|GHTS?|IGTS|HTS)(?=\b|\d)", p):
        return "rights", None
    if _DIV.search(p) and "DIVISION" not in p:
        amounts = _amounts(p)
        return "dividend", (sum(amounts) if amounts else None)
    if "BONUS" in p:
        return "bonus", None
    if "BUY BACK" in p or "BUYBACK" in p:
        return "buyback", None
    return "other", None


def file_date(name: str) -> date:
    m = re.search(r"PR(\d{2})(\d{2})(\d{2})", name, re.I)
    if not m:
        raise ValueError(f"not a PR archive name: {name}")
    return date(2000 + int(m.group(3)), int(m.group(2)), int(m.group(1)))


MCAP_TYPES = ["DATE", "VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "DATE", "DOUBLE", "DOUBLE", "DOUBLE", "DOUBLE", "VARCHAR"]
BC_TYPES = ["DATE", "VARCHAR", "VARCHAR", "VARCHAR", "DATE", "DATE", "DATE", "DATE", "VARCHAR", "VARCHAR", "DOUBLE", "VARCHAR"]


def _bulk(con, table: str, rows: list[list], types: list[str]) -> int:
    """INSERT OR IGNORE all rows in one statement (columns passed as typed lists and zipped by unnest);
    row-by-row executemany is far too slow in DuckDB. Returns rows actually inserted."""
    if not rows:
        return 0
    cols = list(zip(*rows))
    before = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    sel = ", ".join(f"unnest(?::{t}[])" for t in types)
    con.execute(f"INSERT OR IGNORE INTO {table} SELECT DISTINCT * FROM (SELECT {sel})", [list(c) for c in cols])
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] - before


def _member(z: zipfile.ZipFile, prefix: str) -> str | None:
    return next((n for n in z.namelist() if n.lower().startswith(prefix) and n.lower().endswith(".csv")), None)


def load_file(settings: Settings, con: duckdb.DuckDBPyConnection, file_id: str, run_id=None) -> dict:
    name = con.execute("SELECT original_name FROM raw_files WHERE file_id = ?", [file_id]).fetchone()[0]
    fdate = file_date(name)
    try:
        z = zipfile.ZipFile(raw_path(settings, con, file_id))
    except zipfile.BadZipFile as e:
        _ledger(con, file_id, run_id, "rejected", {}, f"bad zip: {e}")
        return {"file_id": file_id, "status": "rejected"}
    counts = {"rows_in_file": 0, "rows_mapped": 0, "rows_inserted": 0}
    detail = []
    mc = _member(z, "mcap")
    if mc:
        rows = []
        for r in csv.reader(io.StringIO(z.read(mc).decode("latin-1"))):
            if len(r) < 10 or r[0].strip().lower().startswith("trade"):
                continue
            d = parse_date(r[0]) or fdate
            rows.append([d, r[1].strip(), r[2].strip(), r[3].strip(), r[4].strip(), parse_date(r[5]), _num(r[6]),
                         _num(r[7]), _num(r[8]), _num(r[9]), file_id])
        counts["rows_in_file"] += len(rows)
        counts["rows_inserted"] += _bulk(con, "market_cap_daily", rows, MCAP_TYPES)
        detail.append(f"mcap {len(rows)}")
    else:
        detail.append("no mcap file")
    bc = _member(z, "bc")
    if bc:
        rows, unparsed, no_date = [], 0, 0
        for r in csv.DictReader(io.StringIO(z.read(bc).decode("latin-1"))):
            r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
            if r.get("SERIES") not in EQUITY_SERIES or not r.get("PURPOSE"):
                continue
            kind, amount = classify(r["PURPOSE"])
            rec, bcs = parse_date(r.get("RECORD_DT")), parse_date(r.get("BC_STRT_DT"))
            ex = parse_date(r.get("EX_DT")) or rec or bcs          # T+1 settlement: ex-date = record date
            if ex is None:
                no_date += 1
                continue
            unparsed += kind == "dividend" and amount is None
            rows.append([fdate, r["SYMBOL"], r["SERIES"], r.get("SECURITY"), rec, bcs, parse_date(r.get("BC_END_DT")), ex,
                         r["PURPOSE"], kind, amount, file_id])
        counts["rows_in_file"] += len(rows)
        counts["rows_inserted"] += _bulk(con, "corporate_action_sightings", rows, BC_TYPES)
        detail.append(f"bc {len(rows)} equity rows ({unparsed} dividends without a rupee amount, {no_date} without any date)")
    counts["rows_mapped"] = counts["rows_in_file"]
    _ledger(con, file_id, run_id, "loaded", counts, "; ".join(detail))
    return {"file_id": file_id, "status": "loaded", **counts}


def _ledger(con, file_id, run_id, status, c, detail):
    con.execute("INSERT OR REPLACE INTO file_loads VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [file_id, LOADER, VERSION, status, None, c.get("rows_in_file"), c.get("rows_mapped"),
                 c.get("rows_inserted", 0), c.get("rows_existing", 0), detail, run_id, utc_now()])


def pending_files(con) -> list[str]:
    return [r[0] for r in con.execute("""
        SELECT f.file_id FROM raw_files f
        WHERE f.source_id = ? AND NOT EXISTS (SELECT 1 FROM file_loads l
              WHERE l.raw_file_id = f.file_id AND l.loader = ? AND l.loader_version = ?)
        ORDER BY f.original_name""", [SOURCE, LOADER, VERSION]).fetchall()]


def load_pending(settings: Settings, con, run_id=None) -> list[dict]:
    return [load_file(settings, con, fid, run_id) for fid in pending_files(con)]


def dividends(con) -> list[tuple]:
    """(symbol, ex_date, amount, purpose): one per symbol and ex-date. The latest file that lists any dividend
    for that ex-date wins; within it, distinct purposes are summed (a final and a special dividend can be
    listed as separate rows; the same text repeated across series counts once). Dividends without a
    rupee amount are excluded."""
    return con.execute("""
        WITH d AS (SELECT * FROM corporate_action_sightings WHERE kind = 'dividend' AND ex_date IS NOT NULL),
        latest AS (SELECT symbol, ex_date, max(file_date) AS f FROM d GROUP BY 1, 2),
        texts AS (SELECT DISTINCT d.symbol, d.ex_date, d.purpose, d.amount FROM d
                  JOIN latest l ON l.symbol = d.symbol AND l.ex_date = d.ex_date AND l.f = d.file_date)
        SELECT symbol, ex_date, sum(amount), string_agg(purpose, ' | ' ORDER BY purpose) FROM texts
        GROUP BY 1, 2 HAVING count(amount) = count(*) AND sum(amount) > 0 ORDER BY 2, 1""").fetchall()
