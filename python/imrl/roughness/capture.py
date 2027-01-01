"""Daily NSE feed capture coverage check (Roughness spec v1.1 §7)."""
from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb

from imrl.events import rules as R

IST = ZoneInfo("Asia/Kolkata")


def _morning_0850_ok(capture_log_path: Path, session_date: date) -> bool:
    if not capture_log_path.exists():
        return False
    target = session_date.isoformat()
    for line in capture_log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts_ist = str(rec.get("ts_ist") or "")
        if rec.get("slot") == "0850" and rec.get("exit_code") == 0 and ts_ist.startswith(target) and ts_ist[11:16] < "09:00":
            return True
    return False


def check_capture(
    con: duckdb.DuckDBPyConnection,
    session_date: date,
    capture_log_path: Path,
) -> dict[str, Any]:
    """Measure share of listed-stock PR filings on `session_date` captured with a timestamp."""
    prev_row = con.execute(
        "SELECT max(obs_date) FROM price_bars WHERE instrument_id = 'NSE_IDX:NIFTY_50' AND obs_date < ?",
        [session_date],
    ).fetchone()
    prev_sess = prev_row[0] if prev_row and prev_row[0] is not None else (session_date - timedelta(days=1))

    win_start_utc = datetime.combine(prev_sess, time(16, 0), tzinfo=IST).astimezone(timezone.utc).replace(tzinfo=None)
    win_end_utc = datetime.combine(session_date, time(16, 55), tzinfo=IST).astimezone(timezone.utc).replace(tzinfo=None)

    pr_syms = {
        r[0]
        for r in con.execute(
            """SELECT DISTINCT p.symbol
               FROM pr_announcements p
               JOIN cm_bar_extras c
                 ON c.obs_date = p.file_date AND c.symbol = p.symbol AND c.series = 'EQ'
               WHERE p.file_date = ?""",
            [session_date],
        ).fetchall()
    }

    news_rows = con.execute(
        """SELECT title, link FROM news_items
           WHERE source_id = 'nse_announcements'
             AND published_precision = 'second'
             AND published_at_utc BETWEEN ? AND ?""",
        [win_start_utc, win_end_utc],
    ).fetchall()

    captured_syms: set[str] = set()
    captured_titles: set[str] = set()
    for title, link in news_rows:
        m = R._NSE_LINK_SYMBOL.search(link or "")
        if m:
            captured_syms.add(m.group(1))
        if title:
            captured_titles.add(R.norm(title))

    title_to_sym: dict[str, str] = {}
    if pr_syms:
        for name, sym in con.execute(
            "SELECT DISTINCT name, symbol FROM instruments WHERE exchange = 'NSE' AND symbol IS NOT NULL AND name IS NOT NULL"
        ).fetchall():
            title_to_sym[R.norm(name)] = sym

    matched = 0
    for sym in pr_syms:
        if sym in captured_syms:
            matched += 1
            continue
        if any(s == sym and norm_t in captured_titles for norm_t, s in title_to_sym.items()):
            matched += 1

    total = len(pr_syms)
    cov = (matched / total) if total > 0 else 0.0
    morning_ok = _morning_0850_ok(capture_log_path, session_date)
    return {
        "session_date": session_date,
        "pr_filings": total,
        "matched_timestamped": matched,
        "coverage_pct": cov,
        "morning_0850_ok": morning_ok,
        "r4_eligible": bool(total > 0 and cov >= 0.95 and morning_ok),
    }
