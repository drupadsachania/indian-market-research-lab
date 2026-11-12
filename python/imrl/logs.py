"""Structured logging: JSON lines to storage/logs/imrl-YYYY-MM-DD.jsonl (IST date) + console."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime

from imrl.config import Settings


class JsonFormatter(logging.Formatter):
    def __init__(self, tz):
        super().__init__()
        self.tz = tz

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, self.tz).isoformat(timespec="seconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        ctx = getattr(record, "ctx", None)
        if ctx:
            entry["ctx"] = ctx
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


def setup_logging(settings: Settings, name: str = "imrl", console: bool = True) -> logging.Logger:
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):  # idempotent: re-setup replaces handlers
        logger.removeHandler(h)
        h.close()
    path = settings.logs_dir / f"imrl-{settings.today().isoformat()}.jsonl"
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(JsonFormatter(settings.tz))
    logger.addHandler(fh)
    if console:
        ch = logging.StreamHandler(sys.stderr)
        ch.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        logger.addHandler(ch)
    return logger
