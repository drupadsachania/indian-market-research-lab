"""Append-only hash-locked validation ledger for Roughness Forecaster v1 (spec v1.1 §6.1, S1)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class LedgerError(RuntimeError):
    """Raised when a sealed run violates the lock, hash, or single-opening rule."""


def file_sha256(path: Path) -> str:
    if not path.exists():
        raise LedgerError(f"Required file missing for hash lock: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spec_config_hashes(root: Path) -> tuple[str, str]:
    spec_sha = file_sha256(root / "docs" / "roughness_v1_spec.md")
    cfg_sha = file_sha256(root / "config" / "roughness.yaml")
    return spec_sha, cfg_sha


def default_ledger_path(root: Path) -> Path:
    return root / "storage" / "roughness" / "ledger.jsonl"


def read_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _append(ledger_path: Path, rec: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def lock(root: Path, ledger_path: Path | None = None) -> dict[str, Any]:
    """Record the SHA-256 of roughness_v1_spec.md and config/roughness.yaml before any sealed run."""
    lp = ledger_path or default_ledger_path(root)
    spec_sha, cfg_sha = spec_config_hashes(root)
    entries = read_ledger(lp)
    for e in entries:
        if e.get("event") == "lock":
            if e.get("spec_sha256") == spec_sha and e.get("config_sha256") == cfg_sha:
                return e
            raise LedgerError("Ledger is already locked to a different spec/config hash.")
    rec = {
        "event": "lock",
        "spec_sha256": spec_sha,
        "config_sha256": cfg_sha,
        "locked_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    _append(lp, rec)
    return rec


def open_sealed(root: Path, window: str, layer: str, ledger_path: Path | None = None) -> dict[str, Any]:
    """Open a sealed window once per layer after verifying locked hashes (S1)."""
    lp = ledger_path or default_ledger_path(root)
    entries = read_ledger(lp)
    locks = [e for e in entries if e.get("event") == "lock"]
    if not locks:
        raise LedgerError("Refusing to open sealed window: spec/config have not been hash-locked yet.")
    cur_spec, cur_cfg = spec_config_hashes(root)
    lk = locks[-1]
    if lk.get("spec_sha256") != cur_spec or lk.get("config_sha256") != cur_cfg:
        raise LedgerError(
            "Refusing to open sealed window: spec or config/roughness.yaml SHA-256 differs from lock."
        )
    for e in entries:
        if e.get("event") == "open" and e.get("window") == window and e.get("layer") == layer:
            raise LedgerError(f"Refusing second opening for window={window!r}, layer={layer!r}.")
    rec = {
        "event": "open",
        "window": window,
        "layer": layer,
        "spec_sha256": cur_spec,
        "config_sha256": cur_cfg,
        "opened_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    _append(lp, rec)
    return rec


def record_result(
    root: Path,
    window: str,
    layer: str,
    summary: dict[str, Any],
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    lp = ledger_path or default_ledger_path(root)
    rec = {
        "event": "result",
        "window": window,
        "layer": layer,
        "summary": summary,
        "recorded_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    _append(lp, rec)
    return rec
