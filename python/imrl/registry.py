"""Source registry and instrument master, loaded from config/*.yaml into DuckDB."""
from __future__ import annotations

from pathlib import Path

import duckdb

from imrl.config import load_yaml

SOURCE_STATUSES = {"automatable", "blocked", "manual", "to_investigate"}
ASSET_CLASSES = {
    "equity_index", "volatility_index", "bond_index", "money_market_index", "equity", "etf",
    "mutual_fund", "gsec", "tbill", "sdl", "future", "option", "ipo", "macro_indicator", "fx",
    "commodity", "sgb", "reit_invit",
}
FREQUENCIES = {"daily", "weekly", "monthly", "quarterly", "annual", "irregular"}


class RegistryError(ValueError):
    pass


def parse_sources(path: Path) -> list[dict]:
    rows, seen = [], set()
    for i, s in enumerate(load_yaml(path).get("sources") or []):
        for key in ("id", "name", "method", "expected_frequency", "automatable", "status"):
            if s.get(key) in (None, ""):
                raise RegistryError(f"{path.name} entry {i}: missing '{key}'")
        if s["id"] in seen:
            raise RegistryError(f"{path.name}: duplicate source id {s['id']!r}")
        if s["status"] not in SOURCE_STATUSES:
            raise RegistryError(f"{path.name} {s['id']}: unknown status {s['status']!r}")
        if s["status"] == "automatable" and not s["automatable"]:
            raise RegistryError(f"{path.name} {s['id']}: status automatable but automatable=false")
        seen.add(s["id"])
        rows.append(s)
    return rows


def parse_instruments(path: Path) -> list[dict]:
    doc = load_yaml(path)
    defaults = doc.get("defaults") or {}
    rows, seen = [], set()
    for i, raw in enumerate(doc.get("instruments") or []):
        inst = {**defaults, **raw}
        for key in ("id", "source_symbol", "asset_class", "currency", "frequency"):
            if inst.get(key) in (None, ""):
                raise RegistryError(f"{path.name} entry {i}: missing '{key}'")
        if inst["id"] in seen:
            raise RegistryError(f"{path.name}: duplicate instrument id {inst['id']!r}")
        if inst["asset_class"] not in ASSET_CLASSES:
            raise RegistryError(f"{path.name} {inst['id']}: unknown asset_class {inst['asset_class']!r}")
        if inst["frequency"] not in FREQUENCIES:
            raise RegistryError(f"{path.name} {inst['id']}: unknown frequency {inst['frequency']!r}")
        seen.add(inst["id"])
        rows.append(inst)
    return rows


def load_sources(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    rows = parse_sources(path)
    con.execute("BEGIN")
    try:
        for s in rows:
            con.execute(
                "INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?,?,?,?,?,?)",
                [s["id"], s["name"], s.get("owner"), s.get("url"), s["method"],
                 s["expected_frequency"], bool(s["automatable"]), s["status"],
                 s.get("limitations"), s.get("last_checked")],
            )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return len(rows)


def load_instruments(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    rows = parse_instruments(path)
    con.execute("BEGIN")
    try:
        for r in rows:
            con.execute(
                "INSERT OR REPLACE INTO instruments VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [r["id"], r.get("name") or r["source_symbol"], r["asset_class"], r.get("category"),
                 r.get("exchange"), r.get("source_id"), r["source_symbol"], r.get("isin"),
                 r["currency"], r["frequency"], bool(r.get("active", True)), r.get("notes")],
            )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return len(rows)
