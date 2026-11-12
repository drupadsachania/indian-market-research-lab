"""Raw file archive (immutable, content-addressed) and Parquet export of processed tables."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
from datetime import datetime
from pathlib import Path

import duckdb

from imrl.config import Settings, utc_now

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def archive_raw(settings: Settings, con: duckdb.DuckDBPyConnection, *, source_id: str,
                data: bytes, original_name: str, original_url: str | None = None,
                content_type: str | None = None, retrieved_at_utc: datetime | None = None) -> str:
    """Store original bytes once and register them. Returns the file_id (sha256).

    Identical content is never stored twice. An existing file is never overwritten: files are
    created with exclusive-create and then marked read-only."""
    file_id = sha256_bytes(data)
    if con.execute("SELECT 1 FROM raw_files WHERE file_id = ?", [file_id]).fetchone():
        return file_id
    retrieved = retrieved_at_utc or utc_now()
    ist_day = retrieved.replace(tzinfo=None)  # folder by retrieval date (UTC date is fine for layout)
    rel = Path(source_id) / f"{ist_day:%Y}" / f"{ist_day:%Y-%m-%d}" / (
        f"{file_id[:12]}_{_SAFE.sub('_', original_name)}")
    dest = settings.raw_dir / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():  # same name + same hash prefix but unregistered: verify before reuse
        if sha256_bytes(dest.read_bytes()) != file_id:
            raise FileExistsError(f"refusing to overwrite different content at {dest}")
    else:
        with open(dest, "xb") as fh:
            fh.write(data)
        os.chmod(dest, stat.S_IREAD)
    con.execute(
        "INSERT INTO raw_files VALUES (?,?,?,?,?,?,?,?)",
        [file_id, source_id, original_url, original_name,
         dest.relative_to(settings.root).as_posix(), len(data), retrieved, content_type],
    )
    return file_id


def raw_path(settings: Settings, con: duckdb.DuckDBPyConnection, file_id: str) -> Path:
    row = con.execute("SELECT local_path FROM raw_files WHERE file_id = ?", [file_id]).fetchone()
    if not row:
        raise KeyError(file_id)
    return settings.root / row[0]


def export_parquet(settings: Settings, con: duckdb.DuckDBPyConnection, table: str) -> Path:
    """Export a processed table to storage/parquet/<table>/year=YYYY/*.parquet.

    Parquet exports are derived data, so they are rebuilt: written to a temp dir, then swapped in."""
    if not re.fullmatch(r"[a-z_]+", table):
        raise ValueError(f"bad table name {table!r}")
    final = settings.parquet_dir / table
    tmp = settings.parquet_dir / f".{table}.tmp"
    old = settings.parquet_dir / f".{table}.old"
    for p in (tmp, old):
        if p.exists():
            shutil.rmtree(p)
    tmp.mkdir(parents=True)
    n = con.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
    if n:
        con.execute(
            f"COPY (SELECT *, year(obs_date) AS year FROM \"{table}\") "
            f"TO '{tmp.as_posix()}' (FORMAT PARQUET, PARTITION_BY (year), OVERWRITE_OR_IGNORE TRUE)"
        )
    if final.exists():
        final.rename(old)
    tmp.rename(final)
    if old.exists():
        shutil.rmtree(old)
    return final
