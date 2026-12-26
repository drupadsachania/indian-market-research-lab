"""DuckDB connection and schema migration."""
from __future__ import annotations

import time
from importlib import resources

import duckdb

from imrl.config import Settings, utc_now  # noqa: F401  (Settings used by compact)

# Ordered, append-only migrations. Never edit a released one: add a new file instead.
MIGRATIONS = [
    (1, "schema.sql"),
    (2, "migrations/002_fetch_events.sql"),
    (3, "migrations/003_file_loads.sql"),
    (4, "migrations/004_forecasts.sql"),
    (5, "migrations/005_cm_bar_extras.sql"),
    (6, "migrations/006_fo_bars.sql"),
    (7, "migrations/007_patterns.sql"),
    (8, "migrations/008_news_events.sql"),
    (9, "migrations/009_index_constituents.sql"),
    (10, "migrations/010_review_queue.sql"),
    (11, "migrations/011_graph_findings.sql"),
    (12, "migrations/012_alpha.sql"),
    (13, "migrations/013_mcap_corporate_actions.sql"),
    (14, "migrations/014_roughness.sql"),
]
SCHEMA_VERSION = MIGRATIONS[-1][0]


def connect(settings: Settings, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    if not read_only:
        settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(settings.db_path), read_only=read_only)
    con.execute(f"SET memory_limit = '{settings.duckdb_memory_limit}'")
    con.execute(f"SET threads = {int(settings.duckdb_threads)}")
    return con


def connect_readonly_with_retry(
    settings: Settings,
    retries: int = 6,
    delay_s: float = 10.0,
) -> duckdb.DuckDBPyConnection:
    """Open DuckDB strictly read-only, retrying on transient write-lock conflicts."""
    if not settings.db_path.exists():
        raise FileNotFoundError(f"database not found: {settings.db_path}")
    for attempt in range(max(1, retries)):
        try:
            return connect(settings, read_only=True)
        except duckdb.IOException as exc:
            msg = str(exc).lower()
            is_lock = any(tok in msg for tok in ("lock", "conflict", "busy"))
            if is_lock and attempt + 1 < retries:
                time.sleep(delay_s)
                continue
            raise


def current_version(con: duckdb.DuckDBPyConnection) -> int:
    exists = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = 'schema_version'"
    ).fetchone()[0]
    if not exists:
        return 0
    v = con.execute("SELECT max(version) FROM schema_version").fetchone()[0]
    return int(v or 0)


def migrate(con: duckdb.DuckDBPyConnection) -> int:
    """Apply pending migrations in order, each in its own transaction. Idempotent."""
    have = current_version(con)
    for version, rel in MIGRATIONS:
        if version <= have:
            continue
        sql = resources.files("imrl").joinpath(rel).read_text(encoding="utf-8")
        con.execute("BEGIN")
        try:
            con.execute(sql)
            con.execute("INSERT INTO schema_version VALUES (?, ?)", [version, utc_now()])
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
    return current_version(con)


def compact(settings: Settings) -> dict:
    """Rewrite the database into a fresh file to drop free blocks left by many small loads.
    Copies, verifies every table's row count, then swaps; the original is kept as *.bak.
    Must run with no other connection open (jobs are sequential)."""
    import os
    src = settings.db_path
    new = src.with_name(src.stem + "_compact.duckdb")
    bak = src.with_name(src.name + ".bak")
    for p in (new, bak):
        if p.exists():
            raise FileExistsError(f"{p} exists; remove it after checking, then re-run")
    before = os.path.getsize(src)
    with duckdb.connect(str(src), read_only=True) as c:
        counts = table_counts(c)
    with duckdb.connect(str(new)) as c:
        c.execute(f"ATTACH '{src.as_posix()}' AS src (READ_ONLY)")
        target = c.execute("SELECT current_database()").fetchone()[0]
        c.execute(f'COPY FROM DATABASE src TO "{target}"')
        c.execute("DETACH src")
        c.execute("CHECKPOINT")
        copied = table_counts(c)
    if copied != counts:
        new.unlink()
        raise RuntimeError(f"row counts differ after copy: {counts} vs {copied}; original untouched")
    src.rename(bak)
    new.rename(src)
    return {"before_bytes": before, "after_bytes": os.path.getsize(src), "tables": len(counts),
            "rows": sum(counts.values()), "backup": str(bak)}


def table_counts(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    names = [r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' ORDER BY 1"
    ).fetchall()]
    return {n: con.execute(f'SELECT count(*) FROM "{n}"').fetchone()[0] for n in names}
