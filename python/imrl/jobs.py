"""Job execution: single-instance lock, run ledger, duplicate-run protection, resume after crash."""
from __future__ import annotations

import json
import os
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta

import duckdb

from imrl.config import Settings, utc_now


class JobAlreadyRunning(RuntimeError):
    pass


@dataclass
class JobContext:
    run_id: str
    job_name: str
    run_key: str
    skipped: bool = False
    detail: str = ""


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _acquire_lock(settings: Settings, job_name: str) -> tuple[str, dict | None]:
    """Create the lock file exclusively. Returns (path, stale_lock_info_or_None)."""
    settings.locks_dir.mkdir(parents=True, exist_ok=True)
    path = settings.locks_dir / f"{job_name}.lock"
    payload = json.dumps({"pid": os.getpid(), "started_utc": utc_now().isoformat()})
    stale = None
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as fh:
                fh.write(payload)
            return str(path), stale
        except FileExistsError:
            try:
                info = json.loads(path.read_text())
                started = datetime.fromisoformat(info["started_utc"])
            except (OSError, ValueError, KeyError):
                info, started = {"pid": -1}, datetime.min
            too_old = utc_now() - started > timedelta(hours=settings.lock_max_age_hours)
            if pid_alive(int(info.get("pid", -1))) and not too_old:
                raise JobAlreadyRunning(f"{job_name} is already running (pid {info.get('pid')})")
            stale = info
            path.unlink(missing_ok=True)  # abandoned lock: recover once
    raise JobAlreadyRunning(f"could not acquire lock for {job_name}")


@contextmanager
def job_run(settings: Settings, con: duckdb.DuckDBPyConnection, job_name: str, run_key: str,
            force: bool = False, logger=None):
    """Use as `with job_run(...) as ctx:`. If ctx.skipped is set, do nothing.

    * one instance per job (lock file); an abandoned lock is recovered and the run it belonged
      to is marked 'interrupted'
    * a run_key that already succeeded is skipped unless force=True
    * failures are recorded with their traceback and re-raised"""
    lock_path, stale = _acquire_lock(settings, job_name)
    try:
        if stale is not None:
            con.execute("UPDATE job_runs SET status = 'interrupted', finished_at_utc = ?, "
                        "detail = 'lock abandoned; recovered by a later run' "
                        "WHERE job_name = ? AND status = 'running'", [utc_now(), job_name])
            if logger:
                logger.warning("recovered abandoned lock", extra={"ctx": {"job": job_name, "stale": stale}})
        ctx = JobContext(run_id=uuid.uuid4().hex, job_name=job_name, run_key=run_key)
        done = con.execute("SELECT run_id FROM job_runs WHERE job_name = ? AND run_key = ? "
                           "AND status = 'succeeded' LIMIT 1", [job_name, run_key]).fetchone()
        if done and not force:
            ctx.skipped = True
            if logger:
                logger.info("already succeeded; skipping", extra={"ctx": {"job": job_name, "run_key": run_key}})
            yield ctx
            return
        con.execute("INSERT INTO job_runs VALUES (?,?,?,'running',?,NULL,?,NULL)",
                    [ctx.run_id, job_name, run_key, utc_now(), os.getpid()])
        if logger:
            logger.info("job started", extra={"ctx": {"job": job_name, "run_key": run_key, "run_id": ctx.run_id}})
        try:
            yield ctx
        except BaseException as exc:
            con.execute("UPDATE job_runs SET status = 'failed', finished_at_utc = ?, detail = ? "
                        "WHERE run_id = ?", [utc_now(), "".join(traceback.format_exception(exc))[-4000:],
                                              ctx.run_id])
            if logger:
                logger.error("job failed", exc_info=exc, extra={"ctx": {"job": job_name, "run_id": ctx.run_id}})
            raise
        con.execute("UPDATE job_runs SET status = 'succeeded', finished_at_utc = ?, detail = ? "
                    "WHERE run_id = ?", [utc_now(), ctx.detail or None, ctx.run_id])
        if logger:
            logger.info("job succeeded", extra={"ctx": {"job": job_name, "run_id": ctx.run_id}})
    finally:
        try:
            os.unlink(lock_path)
        except FileNotFoundError:
            pass
