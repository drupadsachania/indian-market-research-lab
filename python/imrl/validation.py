"""Data-quality checks. They run as SQL inside DuckDB (no full-table loads into Python),
report issues, and never modify data."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb

from imrl.config import Settings, load_yaml, utc_now

PRICE_BAR_COLUMNS = {
    "instrument_id": "VARCHAR", "obs_date": "DATE", "open": "DOUBLE", "high": "DOUBLE",
    "low": "DOUBLE", "close": "DOUBLE", "volume": "DOUBLE", "turnover": "DOUBLE",
    "source_id": "VARCHAR", "frequency": "VARCHAR", "published_at_utc": "TIMESTAMP",
    "retrieved_at_utc": "TIMESTAMP", "quality_status": "VARCHAR", "raw_file_id": "VARCHAR",
    "processing_version": "VARCHAR",
}


@dataclass(frozen=True)
class Issue:
    check: str
    table: str
    severity: str  # error | warning | info
    record_key: str
    detail: str


def _q(con, sql, params=()):
    return con.execute(sql, list(params)).fetchall()


def check_schema(con, table: str, expected: dict[str, str] = PRICE_BAR_COLUMNS) -> list[Issue]:
    cols = {r[0]: r[1] for r in _q(con, f'DESCRIBE "{table}"')}
    issues = [Issue("schema", table, "error", c, f"missing column (expected {t})")
              for c, t in expected.items() if c not in cols]
    issues += [Issue("schema", table, "error", c, f"type {cols[c]} != expected {t}")
               for c, t in expected.items() if c in cols and cols[c] != t]
    return issues


def check_price_bars(con, table: str, settings: Settings, today: date | None = None) -> list[Issue]:
    """All row-level checks for a price_bars-shaped table (the main table or a staging table)."""
    today = today or settings.today()
    issues = check_schema(con, table)
    if any(i.severity == "error" for i in issues):
        return issues  # later checks assume the schema
    t = f'"{table}"'
    key = "instrument_id || '|' || CAST(obs_date AS VARCHAR) || '|' || source_id"

    def add(check, severity, sql, detail_sql="''", params=()):
        for k, d in _q(con, f"SELECT {key}, {detail_sql} FROM {t} WHERE {sql} ORDER BY 1", params):
            issues.append(Issue(check, table, severity, k, d))

    for k, n in _q(con, f"SELECT {key}, count(*) FROM {t} GROUP BY ALL HAVING count(*) > 1 ORDER BY 1"):
        issues.append(Issue("duplicate_key", table, "error", k, f"{n} rows share this key"))
    add("missing_value", "error",
        "close IS NULL OR raw_file_id IS NULL OR retrieved_at_utc IS NULL OR processing_version IS NULL",
        "'close/provenance column is NULL'")
    add("ohlc_inconsistent", "error",
        "close <= 0 OR (high IS NOT NULL AND low IS NOT NULL AND high < low) "
        "OR (high IS NOT NULL AND (close > high OR open > high)) "
        "OR (low IS NOT NULL AND (close < low OR open < low))",
        "concat_ws(' ', 'O=' || coalesce(CAST(open AS VARCHAR), 'NULL'), "
        "'H=' || coalesce(CAST(high AS VARCHAR), 'NULL'), 'L=' || coalesce(CAST(low AS VARCHAR), 'NULL'), "
        "'C=' || coalesce(CAST(close AS VARCHAR), 'NULL'))")
    add("future_date", "error", "obs_date > ?", "'observation date is after today (IST)'", [today])
    specials = sorted(load_special_sessions(settings.config_dir / "market_holidays.yaml"))
    add("weekend_date", "warning",
        "frequency = 'daily' AND isodow(obs_date) IN (6, 7) AND NOT list_contains(?::DATE[], obs_date)",
        "'daily exchange bar on a weekend (not a listed special session)'", [specials])
    # retrieval cannot precede the observation date (IST = UTC+5:30)
    add("retrieved_before_observation", "error",
        "CAST(retrieved_at_utc + INTERVAL 330 MINUTE AS DATE) < obs_date",
        "'retrieved_at_utc is before the observation date'")
    add("unknown_instrument", "error",
        "instrument_id NOT IN (SELECT instrument_id FROM instruments)", "'not in instrument master'")
    # Day-over-day returns only between CONSECUTIVE sessions. A session is any date on which the
    # source has bars (in this table or already stored). Comparing across a gap would turn a
    # multi-month change into a fake one-day spike (seen with Nifty IPO: Apr 2023 -> Jul 2024).
    has_extras = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = 'cm_bar_extras'"
    ).fetchone()[0] > 0
    vix_thresh = max(settings.outlier_abs_log_return, 0.35)
    std_thresh = settings.outlier_abs_log_return
    base_expr = "coalesce(NULLIF(e.prev_close_published, 0), x.prev)" if has_extras else "x.prev"
    extras_join = "LEFT JOIN cm_bar_extras e USING (instrument_id, obs_date, source_id)" if has_extras else ""
    for k, r, thresh in _q(con, f"""
        WITH sessions AS (SELECT DISTINCT source_id, obs_date FROM {t}
                          UNION SELECT DISTINCT source_id, obs_date FROM price_bars),
             s AS (SELECT source_id, obs_date,
                          lag(obs_date) OVER (PARTITION BY source_id ORDER BY obs_date) AS prev_session
                   FROM sessions),
             x AS (SELECT {key} AS k, instrument_id, source_id, obs_date, close,
                          lag(close) OVER (PARTITION BY instrument_id, source_id ORDER BY obs_date) AS prev,
                          lag(obs_date) OVER (PARTITION BY instrument_id, source_id ORDER BY obs_date) AS prev_date
                   FROM {t} WHERE close > 0)
        SELECT x.k, ln(x.close / {base_expr}),
               CASE WHEN i.asset_class = 'volatility_index' THEN ? ELSE ? END AS thresh
        FROM x
        JOIN s USING (source_id, obs_date)
        {extras_join}
        LEFT JOIN instruments i USING (instrument_id)
        WHERE {base_expr} > 0 AND x.prev_date = s.prev_session
          AND abs(ln(x.close / {base_expr})) > CASE WHEN i.asset_class = 'volatility_index' THEN ? ELSE ? END
        ORDER BY 1""", [vix_thresh, std_thresh, vix_thresh, std_thresh]):
        issues.append(Issue("return_outlier", table, "warning", k,
                            f"daily log return {r:+.4f} exceeds ±{thresh}"))
    return issues


def sync_quality_status(con, issues: list[Issue], table: str = "price_bars") -> dict[str, int]:
    """Make quality_status agree with the CURRENT checks: rows with an error -> 'error', with a
    warning -> 'flagged', otherwise 'validated'. Only this metadata column changes, never prices.
    This is how a corrected check (e.g. the gap-aware return test) clears stale flags."""
    sev = {}
    for i in issues:
        if i.table == table and i.record_key.count("|") == 2:
            sev[i.record_key] = "error" if i.severity == "error" or sev.get(i.record_key) == "error" else "flagged"
    key = "instrument_id || '|' || CAST(obs_date AS VARCHAR) || '|' || source_id"
    keys, vals = list(sev), [sev[k] for k in sev]
    before = dict(con.execute(f'SELECT quality_status, count(*) FROM "{table}" GROUP BY 1').fetchall())
    con.execute(f"""UPDATE "{table}" SET quality_status = coalesce(
                        (SELECT v FROM (SELECT unnest(?::VARCHAR[]) AS k, unnest(?::VARCHAR[]) AS v) m
                         WHERE m.k = {key}), 'validated')""", [keys, vals])
    after = dict(con.execute(f'SELECT quality_status, count(*) FROM "{table}" GROUP BY 1').fetchall())
    return {"before": before, "after": after}


def save_issues(con, issues: list[Issue], run_id: str | None = None) -> int:
    now = utc_now()
    for i in issues:
        con.execute("INSERT INTO quality_issues VALUES (?,?,?,?,?,?,?,?)",
                    [uuid.uuid4().hex, run_id, i.check, i.table, i.severity, i.record_key, i.detail, now])
    return len(issues)


# ------------------------------------------------------------------ freshness
def load_holidays(path: Path) -> tuple[set[date], bool]:
    """Returns (holidays, populated). An unpopulated calendar means weekday-only counting."""
    if not path.exists():
        return set(), False
    doc = load_yaml(path)
    days = {date.fromisoformat(str(d)) for d in (doc.get("nse_equity") or [])}
    return days, doc.get("status") == "populated" and bool(days)


def load_special_sessions(path: Path) -> set[date]:
    """Evidence-backed special sessions (e.g. weekend Muhurat) from the calendar file."""
    if not path.exists():
        return set()
    return {date.fromisoformat(str(s["date"])) for s in (load_yaml(path).get("special_sessions") or [])}


def business_days_between(start: date, end: date, holidays: set[date]) -> int:
    """Business days in (start, end]: weekdays that are not holidays."""
    n, d = 0, start
    while d < end:
        d += timedelta(days=1)
        if d.isoweekday() <= 5 and d not in holidays:
            n += 1
    return n


def freshness_report(con, settings: Settings, today: date | None = None) -> list[dict]:
    """Per active daily instrument: latest observation, business-day lag and status.

    Status is fresh, stale or unavailable (no data). Missing data is never filled in."""
    today = today or settings.today()
    holidays, populated = load_holidays(settings.config_dir / "market_holidays.yaml")
    rows = _q(con, """
        SELECT i.instrument_id, i.asset_class, max(p.obs_date)
        FROM instruments i LEFT JOIN price_bars p USING (instrument_id)
        WHERE i.active AND i.frequency = 'daily'
        GROUP BY ALL ORDER BY 1""")
    out = []
    for inst, asset_class, last in rows:
        if last is None:
            out.append(dict(instrument_id=inst, asset_class=asset_class, last_obs=None, lag=None,
                            status="unavailable", calendar="holidays" if populated else "weekdays_only"))
            continue
        lag = business_days_between(last, today, holidays)
        out.append(dict(instrument_id=inst, asset_class=asset_class, last_obs=last, lag=lag,
                        status="fresh" if lag <= settings.stale_after_business_days else "stale",
                        calendar="holidays" if populated else "weekdays_only"))
    return out
