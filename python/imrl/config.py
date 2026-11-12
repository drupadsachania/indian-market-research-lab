"""Settings loading. All paths resolve against an explicit repository root."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

DEFAULT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return data


@dataclass(frozen=True)
class Settings:
    root: Path
    tz: ZoneInfo
    processing_version: str
    db_path: Path
    raw_dir: Path
    processed_dir: Path
    parquet_dir: Path
    reports_dir: Path
    logs_dir: Path
    locks_dir: Path
    duckdb_memory_limit: str
    duckdb_threads: int
    outlier_abs_log_return: float
    stale_after_business_days: int
    lock_max_age_hours: float

    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.processed_dir, self.parquet_dir, self.reports_dir,
                  self.logs_dir, self.locks_dir, self.db_path.parent):
            d.mkdir(parents=True, exist_ok=True)

    def today(self) -> date:
        """Today's date in the market timezone (IST)."""
        return datetime.now(self.tz).date()


def utc_now() -> datetime:
    """Naive UTC timestamp. All *_utc columns store UTC without tzinfo."""
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def load_settings(root: Path | str | None = None) -> Settings:
    root = Path(root).resolve() if root else DEFAULT_ROOT
    cfg = load_yaml(root / "config" / "settings.yaml")
    p = cfg["paths"]
    return Settings(
        root=root,
        tz=ZoneInfo(cfg["timezone"]),
        processing_version=str(cfg["processing_version"]),
        db_path=root / p["database"],
        raw_dir=root / p["raw"],
        processed_dir=root / p["processed"],
        parquet_dir=root / p["parquet"],
        reports_dir=root / p["reports"],
        logs_dir=root / p["logs"],
        locks_dir=root / p["locks"],
        duckdb_memory_limit=str(cfg["duckdb"]["memory_limit"]),
        duckdb_threads=int(cfg["duckdb"]["threads"]),
        outlier_abs_log_return=float(cfg["validation"]["outlier_abs_log_return"]),
        stale_after_business_days=int(cfg["validation"]["stale_after_business_days"]),
        lock_max_age_hours=float(cfg["jobs"]["lock_max_age_hours"]),
    )
