"""NSE index constituent lists (ind_nifty50list.csv, ind_nifty500list.csv) -> index_constituents."""
from __future__ import annotations

import csv
import io

import duckdb

from imrl.config import Settings, utc_now
from imrl.storage import raw_path

LOADER, VERSION = "nse_constituents", "1"
INDEX_FOR_SOURCE = {"nse_const_nifty50": "NSE_IDX:NIFTY_50", "nse_const_nifty500": "NSE_IDX:NIFTY_500"}
REQUIRED = ["Company Name", "Industry", "Symbol", "Series", "ISIN Code"]


def load_file(settings: Settings, con: duckdb.DuckDBPyConnection, file_id: str, run_id=None) -> dict:
    source_id, retrieved = con.execute("SELECT source_id, retrieved_at_utc FROM raw_files WHERE file_id = ?",
                                       [file_id]).fetchone()
    text = raw_path(settings, con, file_id).read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
    if missing:
        _ledger(con, file_id, run_id, "rejected", {}, f"missing columns {missing}")
        return {"file_id": file_id, "status": "rejected", "detail": f"missing columns {missing}"}
    rows = [[INDEX_FOR_SOURCE[source_id], retrieved, r["Symbol"].strip(), r["ISIN Code"].strip() or None,
             r["Company Name"].strip(), r["Industry"].strip() or None, r["Series"].strip() or None, file_id]
            for r in reader if r.get("Symbol", "").strip()]
    con.executemany("INSERT OR IGNORE INTO index_constituents VALUES (?,?,?,?,?,?,?,?)", rows)
    counts = {"rows_in_file": len(rows), "rows_mapped": len(rows), "rows_inserted": len(rows)}
    _ledger(con, file_id, run_id, "loaded", counts, None)
    return {"file_id": file_id, "status": "loaded", **counts}


def _ledger(con, file_id, run_id, status, c, detail):
    con.execute("INSERT OR REPLACE INTO file_loads VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [file_id, LOADER, VERSION, status, None, c.get("rows_in_file"), c.get("rows_mapped"),
                 c.get("rows_inserted", 0), c.get("rows_existing", 0), detail, run_id, utc_now()])


def pending_files(con) -> list[str]:
    return [r[0] for r in con.execute(f"""
        SELECT f.file_id FROM raw_files f
        WHERE f.source_id IN {tuple(INDEX_FOR_SOURCE)} AND NOT EXISTS (SELECT 1 FROM file_loads l
              WHERE l.raw_file_id = f.file_id AND l.loader = ? AND l.loader_version = ?)
        ORDER BY f.retrieved_at_utc""", [LOADER, VERSION]).fetchall()]


def load_pending(settings: Settings, con, run_id=None) -> list[dict]:
    return [load_file(settings, con, fid, run_id) for fid in pending_files(con)]


def current(con) -> list[tuple]:
    """Latest membership per index: (index_id, symbol, isin, company_name, industry)."""
    return con.execute("""
        WITH last AS (SELECT index_id, max(snapshot_utc) AS t FROM index_constituents GROUP BY 1)
        SELECT c.index_id, c.symbol, c.isin, c.company_name, c.industry FROM index_constituents c
        JOIN last USING (index_id) WHERE c.snapshot_utc = last.t ORDER BY 1, 2""").fetchall()
