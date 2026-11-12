"""Import the fetcher's append-only manifest (storage/raw/_manifests/fetch_manifest.jsonl) into
DuckDB: fetch_events (every attempt), raw_files (archived originals, after an integrity check)
and source_checks (availability history). Re-importing is a no-op."""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import duckdb

from imrl.config import Settings, utc_now
from imrl.storage import sha256_bytes
from imrl.validation import Issue, save_issues

REQUIRED = ("event_id", "source_id", "target_date", "url", "outcome", "retrieved_at_utc")
REACHABLE = {"archived", "duplicate_content", "not_published"}  # the source answered properly


def manifest_path(settings: Settings) -> Path:
    return settings.raw_dir / "_manifests" / "fetch_manifest.jsonl"


def import_manifest(settings: Settings, con: duckdb.DuckDBPyConnection, path: Path | None = None,
                    run_id: str | None = None) -> Counter:
    path = path or manifest_path(settings)
    counts: Counter = Counter()
    if not path.exists():
        return counts
    issues: list[Issue] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} line {lineno}: corrupt manifest entry ({exc})") from exc
            missing = [k for k in REQUIRED if ev.get(k) in (None, "")]
            if missing:
                raise ValueError(f"{path} line {lineno}: missing {missing}")
            if con.execute("SELECT 1 FROM fetch_events WHERE event_id = ?", [ev["event_id"]]).fetchone():
                counts["already_imported"] += 1
                continue
            retrieved = datetime.fromisoformat(ev["retrieved_at_utc"])
            outcome = ev["outcome"]
            if outcome == "archived":
                local = settings.root / ev["local_path"]
                if not local.exists() or sha256_bytes(local.read_bytes()) != ev.get("file_id"):
                    issues.append(Issue("raw_integrity", "raw_files", "error", ev["local_path"] or "",
                                        "archived file missing or its sha256 does not match the manifest"))
                    outcome = "integrity_failed"
                elif not con.execute("SELECT 1 FROM raw_files WHERE file_id = ?", [ev["file_id"]]).fetchone():
                    con.execute("INSERT INTO raw_files VALUES (?,?,?,?,?,?,?,?)",
                                [ev["file_id"], ev["source_id"], ev["url"], ev.get("original_name") or local.name,
                                 ev["local_path"], ev.get("size_bytes") or local.stat().st_size, retrieved,
                                 ev.get("content_type")])
                    counts["raw_files_added"] += 1
            con.execute("INSERT INTO fetch_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        [ev["event_id"], ev["source_id"], ev["target_date"], ev["url"], outcome,
                         ev.get("http_status"), ev.get("file_id"), ev.get("local_path"), ev.get("size_bytes"),
                         retrieved, ev.get("detail"), ev.get("fetcher_version"), utc_now()])
            con.execute("INSERT INTO source_checks VALUES (?,?,?,?,?,?)",
                        [ev["source_id"], retrieved, ev["url"], ev.get("http_status"),
                         outcome in REACHABLE, f"{outcome}: {ev.get('detail') or ''}".strip(": ")])
            counts[outcome] += 1
    if issues:
        save_issues(con, issues, run_id)
    return counts
