"""The manifest format here is the one rust/ingestion/src/archive.rs writes (Event struct)."""
import hashlib
import json

import pytest

from imrl import raw_import
from tests.conftest import FIXTURES


def _event(eid, outcome, target="2026-11-06", **kw):
    base = dict(event_id=eid, source_id="nse_index_close", target_date=target,
                url=f"https://nsearchives.nseindia.com/content/indices/ind_close_all_{eid}.csv",
                outcome=outcome, http_status=None, file_id=None, original_name=None, local_path=None,
                size_bytes=None, content_type=None, retrieved_at_utc="2026-11-08T05:00:00",
                detail=None, fetcher_version="0.1.0")
    base.update(kw)
    return base


def _place(settings, data: bytes, name: str):
    fid = hashlib.sha256(data).hexdigest()
    rel = f"storage/raw/nse_index_close/2026/2026-11-08/{fid[:12]}_{name}"
    (settings.root / rel).parent.mkdir(parents=True, exist_ok=True)
    (settings.root / rel).write_bytes(data)
    return fid, rel


def test_import_is_complete_checked_and_idempotent(settings, con):
    real = (FIXTURES / "nse_ind_close_all_06112026.csv").read_bytes()
    fid, rel = _place(settings, real, "ind_close_all_06112026.csv")
    bad_fid, bad_rel = _place(settings, b"Index Name,Index Date\n", "tampered.csv")
    events = [
        _event("a", "archived", http_status=200, file_id=fid, local_path=rel, size_bytes=len(real),
               original_name="ind_close_all_06112026.csv", content_type="text/csv"),
        _event("b", "not_published", target="2026-11-05", http_status=404, detail="no file for this date"),
        _event("c", "failed", target="2026-11-04", detail="connection reset"),
        _event("d", "archived", target="2026-11-03", http_status=200, file_id="0" * 64, local_path=bad_rel),
    ]
    mp = raw_import.manifest_path(settings)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

    counts = raw_import.import_manifest(settings, con)
    assert counts == {"archived": 1, "raw_files_added": 1, "not_published": 1, "failed": 1, "integrity_failed": 1}
    assert con.execute("SELECT file_id, size_bytes FROM raw_files").fetchall() == [(fid, len(real))]
    ok = dict(con.execute("SELECT url, ok FROM source_checks").fetchall())
    assert sum(ok.values()) == 2  # archived + not_published: the source answered properly
    assert con.execute("SELECT count(*) FROM quality_issues WHERE check_name='raw_integrity'").fetchone()[0] == 1

    again = raw_import.import_manifest(settings, con)
    assert again == {"already_imported": 4}
    assert con.execute("SELECT count(*) FROM fetch_events").fetchone()[0] == 4


def test_corrupt_manifest_line_fails_loudly(settings, con):
    mp = raw_import.manifest_path(settings)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text('{"event_id": "x"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        raw_import.import_manifest(settings, con)
