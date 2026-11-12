"""Forecast accountability (Phase 7 seed).

* `record` refuses forecasts created at or after the event's lock time.
* Forecasts are never updated or deleted: this module only INSERTs. Each forecast is also written
  as canonical JSON to storage/forecasts/<id>.json (read-only), and its SHA-256 is stored, so
  `verify` detects any later edit to either copy.
* `score` writes to forecast_outcomes; the forecast row is untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
from datetime import date, datetime, timezone

import duckdb

from imrl.config import Settings, utc_now

FIELDS = ["forecast_id", "created_at_utc", "locks_before_utc", "event", "instrument", "horizon",
          "reference_date", "reference_value", "target_date", "direction", "range_low", "range_high",
          "probability", "probability_method", "confidence", "evidence", "contrary_evidence",
          "limitations", "model_version"]
FLAT_BAND = 0.0005  # |return| below 0.05% counts as flat: not 'up', not 'down'


class ForecastLocked(RuntimeError):
    pass


def _canonical(rec: dict) -> str:
    def enc(v):
        return v.isoformat() if isinstance(v, (date, datetime)) else v
    return json.dumps({k: enc(rec[k]) for k in FIELDS}, sort_keys=True, ensure_ascii=False)


def record(settings: Settings, con: duckdb.DuckDBPyConnection, *, now_utc: datetime | None = None, **f) -> str:
    now = now_utc or utc_now()
    if now >= f["locks_before_utc"]:
        raise ForecastLocked(f"event locked at {f['locks_before_utc']} UTC; it is {now} UTC")
    if f["direction"] not in {"up", "down", "outperform", "none"}:
        raise ValueError(f"bad direction {f['direction']!r}")
    if f.get("probability") is not None and not f.get("probability_method"):
        raise ValueError("a probability needs a stated probability_method")
    rec = {k: f.get(k) for k in FIELDS}
    rec["forecast_id"] = uuid.uuid4().hex
    rec["created_at_utc"] = now
    text = _canonical(rec)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    out = settings.root / "storage" / "forecasts" / f"{rec['forecast_id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as fh:
        fh.write(text)
    os.chmod(out, stat.S_IREAD)
    con.execute(f"INSERT INTO forecasts VALUES ({','.join('?' * (len(FIELDS) + 1))})",
                [rec[k] for k in FIELDS] + [digest])
    return rec["forecast_id"]


def verify(settings: Settings, con: duckdb.DuckDBPyConnection) -> list[str]:
    """Return ids whose DB row, JSON copy and stored hash don't all agree (empty list = intact)."""
    bad = []
    cols = FIELDS + ["content_sha256"]
    for row in con.execute(f"SELECT {', '.join(cols)} FROM forecasts").fetchall():
        rec = dict(zip(cols, row))
        text = _canonical(rec)
        path = settings.root / "storage" / "forecasts" / f"{rec['forecast_id']}.json"
        file_text = path.read_text(encoding="utf-8") if path.exists() else None
        if hashlib.sha256(text.encode()).hexdigest() != rec["content_sha256"] or file_text != text:
            bad.append(rec["forecast_id"])
    return bad


def score(con: duckdb.DuckDBPyConnection, forecast_id: str, actual_value: float, *,
          source_file_id: str | None = None, note: str | None = None,
          benchmark_return: float | None = None) -> dict:
    f = dict(zip(FIELDS, con.execute(f"SELECT {', '.join(FIELDS)} FROM forecasts WHERE forecast_id=?",
                                     [forecast_id]).fetchone()))
    ret = actual_value / f["reference_value"] - 1
    if f["direction"] == "up":
        hit = ret > FLAT_BAND
    elif f["direction"] == "down":
        hit = ret < -FLAT_BAND
    elif f["direction"] == "outperform":
        if benchmark_return is None:
            raise ValueError("an 'outperform' forecast needs benchmark_return")
        hit = ret > benchmark_return
    else:
        hit = None
    in_range = None if f["range_low"] is None else (f["range_low"] <= ret <= f["range_high"])
    brier = None if f["probability"] is None or hit is None else (f["probability"] - (1.0 if hit else 0.0)) ** 2
    scored_at = datetime.now(timezone.utc).replace(tzinfo=None)  # full precision: re-scoring adds a row
    con.execute("INSERT INTO forecast_outcomes VALUES (?,?,?,?,?,?,?,?,?)",
                [forecast_id, scored_at, actual_value, ret, hit, in_range, brier, source_file_id, note])
    return {"instrument": f["instrument"], "direction": f["direction"], "return": ret,
            "direction_correct": hit, "in_range": in_range, "brier": brier}
