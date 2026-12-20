"""RSS snapshots (config/sources.yaml, method rss_snapshot) -> news_items.

Each archived snapshot is parsed; items already seen (same source and guid/link/title) are
skipped, so news_items holds one row per distinct item with the snapshot that first contained it.
Only headline, publisher summary, link and timestamps are kept; article pages are never fetched.
Python's bundled expat refuses external entities and limits entity expansion, so plain
ElementTree is safe for these feeds."""
from __future__ import annotations

import hashlib
import html
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import duckdb

from imrl.config import Settings, utc_now
from imrl.storage import raw_path

LOADER, VERSION = "news_rss", "1"
IST = ZoneInfo("Asia/Kolkata")
# Feeds whose RFC 822 dates say "GMT" but carry IST wall-clock time. Evidence (2026-12-20): BSE's
# announcements feed was fetched at 19:04 IST with <lastBuildDate>Sun, 20 Dec 2026 19:04:02 GMT.
IST_LABELLED_GMT = frozenset({"bse_notices"})
SUMMARY_MAX = 1000
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def clean(text: str | None) -> str:
    if not text:
        return ""
    t = html.unescape(html.unescape(text))         # some feeds double-escape (&amp;nbsp;)
    return _WS.sub(" ", _TAG.sub(" ", t)).replace(" ", " ").strip()


def parse_date(raw: str | None, *, ist_wall_clock: bool = False) -> tuple[datetime | None, str]:
    """-> (naive UTC datetime, precision). Formats seen: RFC 822 with offset (publishers),
    '12-Nov-2026 21:09:08' (NSE and BSE announcements, IST), '12 Nov, 2026 +0530' (SEBI, date only).
    ist_wall_clock: read an RFC 822 time as IST whatever zone it is labelled with (IST_LABELLED_GMT)."""
    if not raw or not raw.strip():
        return None, "none"
    s = raw.strip()
    for fmt, prec in (("%d-%b-%Y %H:%M:%S", "second"), ("%d %b, %Y %z", "day"), ("%d %b %Y %z", "day")):
        try:
            d = datetime.strptime(s, fmt)
            d = d.replace(tzinfo=IST) if d.tzinfo is None else d
            return d.astimezone(timezone.utc).replace(tzinfo=None), prec
        except ValueError:
            pass
    try:
        d = parsedate_to_datetime(s)
        if d.tzinfo is None or ist_wall_clock:
            d = d.replace(tzinfo=IST)
        return d.astimezone(timezone.utc).replace(tzinfo=None), "second"
    except (TypeError, ValueError):
        return None, "none"


def item_key(source_id: str, guid: str, link: str, title: str, pub: str) -> str:
    basis = guid or link or f"{title}|{pub}"
    if source_id == "nse_financial_results":         # one generic link for every item: key on content
        basis = f"{title}|{pub}"
    return hashlib.sha256(f"{source_id}|{basis}".encode()).hexdigest()[:32]


def parse_feed(body: bytes) -> list[dict]:
    root = ET.fromstring(body.lstrip(b"\xef\xbb\xbf").strip())
    out = []
    for it in root.iter("item"):
        g = lambda tag: (it.findtext(tag) or "").strip()
        out.append({"title": clean(g("title")), "summary": clean(g("description"))[:SUMMARY_MAX],
                    "link": g("link"), "guid": g("guid"), "pub": g("pubDate")})
    return out


def load_file(settings: Settings, con: duckdb.DuckDBPyConnection, file_id: str, run_id=None) -> dict:
    source_id, retrieved = con.execute("SELECT source_id, retrieved_at_utc FROM raw_files WHERE file_id = ?",
                                       [file_id]).fetchone()
    try:
        items = parse_feed(raw_path(settings, con, file_id).read_bytes())
    except ET.ParseError as e:
        _ledger(con, file_id, run_id, "rejected", {}, f"XML parse error: {e}")
        return {"file_id": file_id, "status": "rejected", "detail": f"XML parse error: {e}"}
    rows, seen = [], set()
    for it in items:
        if not it["title"]:
            continue
        key = item_key(source_id, it["guid"], it["link"], it["title"], it["pub"])
        if key in seen:
            continue
        seen.add(key)
        ts, prec = parse_date(it["pub"], ist_wall_clock=source_id in IST_LABELLED_GMT)
        rows.append([key, source_id, it["title"], it["summary"] or None, it["link"] or None, it["guid"] or None,
                     ts, prec, it["pub"] or None, retrieved, file_id, VERSION])
    con.execute("BEGIN")
    try:
        before = con.execute("SELECT count(*) FROM news_items").fetchone()[0]
        if rows:                                           # a feed can be published with no items
            con.executemany("INSERT OR IGNORE INTO news_items VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        new = con.execute("SELECT count(*) FROM news_items").fetchone()[0] - before
        counts = {"rows_in_file": len(items), "rows_mapped": len(rows), "rows_inserted": new,
                  "rows_existing": len(rows) - new}
        _ledger(con, file_id, run_id, "loaded", counts, None)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return {"file_id": file_id, "status": "loaded", **counts}


def _ledger(con, file_id, run_id, status, c, detail):
    con.execute("INSERT OR REPLACE INTO file_loads VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [file_id, LOADER, VERSION, status, None, c.get("rows_in_file"), c.get("rows_mapped"),
                 c.get("rows_inserted", 0), c.get("rows_existing", 0), detail, run_id, utc_now()])


def pending_files(con) -> list[str]:
    return [r[0] for r in con.execute("""
        SELECT f.file_id FROM raw_files f JOIN sources s ON s.source_id = f.source_id
        WHERE s.method = 'rss_snapshot' AND NOT EXISTS (SELECT 1 FROM file_loads l WHERE l.raw_file_id = f.file_id
              AND l.loader = ? AND l.loader_version = ?)
        ORDER BY f.retrieved_at_utc""", [LOADER, VERSION]).fetchall()]


def load_pending(settings: Settings, con, run_id=None) -> list[dict]:
    return [load_file(settings, con, fid, run_id) for fid in pending_files(con)]
