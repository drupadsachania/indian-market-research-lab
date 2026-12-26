"""Point-in-time results calendar & evening PR filing flags (Roughness spec v1.1 §2.3, §2.4, §3.3, §3.4)."""
from __future__ import annotations

import re
from datetime import date
from typing import Any

import duckdb

_MOVE_RE = re.compile(r"re-?scheduled|postponed|cancel|revised", re.I)

R3_GROUPS: dict[str, frozenset[str]] = {
    "outcome": frozenset({"results", "board_outcome", "press_release"}),
    "deal": frozenset({"acquisition", "order_win", "merger", "capacity"}),
    "capital": frozenset({"fund_raising", "allotment", "buyback", "bonus_split", "dividend"}),
    "people_legal": frozenset({"management_change", "litigation", "material_issue", "credit_rating"}),
    "query": frozenset({"exchange_clarification"}),
}


def weekday_sessions(con: duckdb.DuckDBPyConnection) -> list[date]:
    """Return ordered weekday NSE sessions (Spec §1: weekend special sessions excluded)."""
    return [
        r[0]
        for r in con.execute(
            """SELECT DISTINCT obs_date FROM price_bars
               WHERE instrument_id = 'NSE_IDX:NIFTY_50' AND isodow(obs_date) <= 5
               ORDER BY 1"""
        ).fetchall()
    ]


def calendar_states(con: duckdb.DuckDBPyConnection, sessions: list[date]) -> dict[date, str]:
    """Classify each session t using the 17 sessions ending at t (§2.4)."""
    status_by_date = dict(
        con.execute("SELECT file_date, status FROM pr_file_status WHERE member = 'bm'").fetchall()
    )
    out: dict[date, str] = {}
    for idx, d in enumerate(sessions):
        win = sessions[max(0, idx - 16) : idx + 1]
        bad = sum(1 for w in win if status_by_date.get(w, "missing") in ("empty", "missing"))
        if bad == 0:
            out[d] = "known"
        elif bad <= 4:
            out[d] = "partial"
        else:
            out[d] = "unknown"
    return out


def active_meetings_as_of(con: duckdb.DuckDBPyConnection, as_of: date) -> dict[tuple[str, date], bool]:
    """Return {(key, meeting_date): is_results} known at evening of `as_of` (§2.3).

    `key` is `instrument_id` if present, else `symbol`.
    """
    rows = con.execute(
        """SELECT COALESCE(instrument_id, symbol) AS k, file_date, meeting_date, is_results, purpose_text
           FROM board_meetings
           WHERE file_date <= ? AND file_date < meeting_date
           ORDER BY k, file_date, meeting_date""",
        [as_of],
    ).fetchall()

    # Track {key: {meeting_date: (first_file_date, is_results)}}
    active_by_key: dict[str, dict[date, tuple[date, bool]]] = {}
    for key, fdate, mdate, is_res, ptxt in rows:
        bucket = active_by_key.setdefault(key, {})
        if _MOVE_RE.search(ptxt or ""):
            # Drop earlier-noticed dates from this move notice's file_date onward
            for old_m in [m for m, (fd, _) in bucket.items() if fd < fdate]:
                del bucket[old_m]
            if "cancel" in (ptxt or "").lower():
                continue
        prev = bucket.get(mdate)
        bucket[mdate] = (fdate if prev is None else prev[0], bool(is_res) or (prev[1] if prev else False))

    out: dict[tuple[str, date], bool] = {}
    for key, m_map in active_by_key.items():
        for mdate, (_, is_res) in m_map.items():
            out[(key, mdate)] = is_res
    return out


def build_session_flags(
    con: duckdb.DuckDBPyConnection,
    sessions: list[date],
    *,
    max_date: date | None = None,
) -> dict[tuple[date, str], dict[str, Any]]:
    """Build point-in-time R2 calendar + R3 filing flags for every session in `sessions`.

    Strictly incremental in `file_date` so future files (`> t`) never affect session `t` (L3/L4).
    """
    if max_date is not None:
        sessions = [s for s in sessions if s <= max_date]
    if not sessions:
        return {}

    end_d = sessions[-1]
    cal_state = calendar_states(con, sessions)
    an_status = dict(
        con.execute("SELECT file_date, status FROM pr_file_status WHERE member = 'an'").fetchall()
    )

    bm_rows = con.execute(
        """SELECT file_date, COALESCE(instrument_id, symbol) AS k, meeting_date, is_results, purpose_text
           FROM board_meetings
           WHERE file_date <= ? AND file_date < meeting_date
           ORDER BY file_date, k, meeting_date""",
        [end_d],
    ).fetchall()
    bm_by_file: dict[date, list[tuple[str, date, bool, str]]] = {}
    for fdate, key, mdate, is_res, ptxt in bm_rows:
        bm_by_file.setdefault(fdate, []).append((key, mdate, bool(is_res), ptxt or ""))

    an_rows = con.execute(
        """SELECT file_date, COALESCE(instrument_id, symbol) AS k, subcategory, is_routine
           FROM pr_announcements
           WHERE file_date <= ?""",
        [end_d],
    ).fetchall()
    an_by_file: dict[date, list[tuple[str, str, bool]]] = {}
    for fdate, key, sub, routine in an_rows:
        an_by_file.setdefault(fdate, []).append((key, sub, bool(routine)))

    # Active meetings keyed by k -> {meeting_date: (notice_file_date, is_results)}
    active: dict[str, dict[date, tuple[date, bool]]] = {}
    out: dict[tuple[date, str], dict[str, Any]] = {}

    for idx, t in enumerate(sessions):
        prev_t = sessions[idx - 1] if idx > 0 else None
        next_t = sessions[idx + 1] if idx + 1 < len(sessions) else None

        # Apply notices arriving on file_date == t
        for key, mdate, is_res, ptxt in bm_by_file.get(t, []):
            bucket = active.setdefault(key, {})
            if _MOVE_RE.search(ptxt):
                for old_m in [m for m, (fd, _) in bucket.items() if fd < t]:
                    del bucket[old_m]
                if "cancel" in ptxt.lower():
                    continue
            prev = bucket.get(mdate)
            bucket[mdate] = (t if prev is None else prev[0], is_res or (prev[1] if prev else False))

        # R2 flags for session t (forecasting t+1)
        c_state = cal_state[t]
        keys_today: set[str] = set()
        r2_for_t: dict[str, dict[str, Any]] = {}
        for key, m_map in active.items():
            res_next = res_today = res_prev = oth_next = oth_today = 0
            for mdate, (notice_fd, is_res) in m_map.items():
                if next_t is not None and t < mdate <= next_t:
                    if is_res:
                        res_next = 1
                    else:
                        oth_next = 1
                elif mdate == t:
                    if is_res:
                        res_today = 1
                    else:
                        oth_today = 1
                elif prev_t is not None and mdate == prev_t and notice_fd < prev_t:
                    if is_res:
                        res_prev = 1
            if res_next or res_today or res_prev or oth_next or oth_today:
                keys_today.add(key)
                r2_for_t[key] = {
                    "results_next": res_next,
                    "results_today": res_today,
                    "results_prev": res_prev,
                    "other_next": oth_next,
                    "other_today": oth_today,
                    "calendar_state": c_state,
                    "outcome": 0,
                    "deal": 0,
                    "capital": 0,
                    "people_legal": 0,
                    "query": 0,
                    "routine": 0,
                }

        # R3 flags for session t (only if an file is 'loaded', not thin/empty/missing)
        if an_status.get(t) == "loaded":
            for key, sub, is_routine in an_by_file.get(t, []):
                rec = r2_for_t.get(key)
                if rec is None:
                    rec = {
                        "results_next": 0,
                        "results_today": 0,
                        "results_prev": 0,
                        "other_next": 0,
                        "other_today": 0,
                        "calendar_state": c_state,
                        "outcome": 0,
                        "deal": 0,
                        "capital": 0,
                        "people_legal": 0,
                        "query": 0,
                        "routine": 0,
                    }
                    r2_for_t[key] = rec
                if is_routine:
                    rec["routine"] = 1
                else:
                    for grp, subs in R3_GROUPS.items():
                        if sub in subs:
                            if grp == "outcome" and rec["results_today"] == 1:
                                continue
                            rec[grp] = 1

        for key, rec in r2_for_t.items():
            out[(t, key)] = rec

    return out
