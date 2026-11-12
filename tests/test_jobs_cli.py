import json
import subprocess
import sys

import pytest

from imrl import cli
from imrl.config import utc_now
from imrl.jobs import JobAlreadyRunning, job_run


def test_success_is_recorded_and_duplicate_run_skipped(settings, con):
    with job_run(settings, con, "daily_ingest", "2026-11-06") as ctx:
        assert not ctx.skipped
    with job_run(settings, con, "daily_ingest", "2026-11-06") as ctx:
        assert ctx.skipped
    with job_run(settings, con, "daily_ingest", "2026-11-06", force=True) as ctx:
        assert not ctx.skipped
    rows = con.execute("SELECT status FROM job_runs WHERE job_name='daily_ingest'").fetchall()
    assert [r[0] for r in rows] == ["succeeded", "succeeded"]
    assert not (settings.locks_dir / "daily_ingest.lock").exists()


def test_failure_is_recorded_and_reraised(settings, con):
    with pytest.raises(ZeroDivisionError):
        with job_run(settings, con, "analysis", "k1"):
            1 / 0
    status, detail = con.execute("SELECT status, detail FROM job_runs WHERE job_name='analysis'").fetchone()
    assert status == "failed" and "ZeroDivisionError" in detail
    with job_run(settings, con, "analysis", "k1") as ctx:  # a failed key is retried, not skipped
        assert not ctx.skipped


def test_live_lock_blocks_second_instance(settings, con):
    with job_run(settings, con, "weekly", "w1"):
        with pytest.raises(JobAlreadyRunning):
            with job_run(settings, con, "weekly", "w2"):
                pass


def test_abandoned_lock_is_recovered_and_run_marked_interrupted(settings, con):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    con.execute("INSERT INTO job_runs VALUES ('old','weekly','w0','running',?,NULL,?,NULL)",
                [utc_now(), dead.pid])
    (settings.locks_dir / "weekly.lock").write_text(json.dumps({"pid": dead.pid, "started_utc": utc_now().isoformat()}))
    with job_run(settings, con, "weekly", "w1") as ctx:
        assert not ctx.skipped
    assert con.execute("SELECT status FROM job_runs WHERE run_id='old'").fetchone()[0] == "interrupted"


def test_cli_init_status_validate_export(settings, capsys):
    root = str(settings.root)
    assert cli.main(["--root", root, "status"]) == 2          # refuses before init
    assert cli.main(["--root", root, "init"]) == 0
    assert cli.main(["--root", root, "init"]) == 0            # re-runnable
    assert cli.main(["--root", root, "status"]) == 0
    assert cli.main(["--root", root, "validate"]) == 0        # empty table: no issues
    assert cli.main(["--root", root, "export-parquet"]) == 0
    out = capsys.readouterr().out
    assert "unavailable=" in out and "blocked" in out
    logs = list(settings.logs_dir.glob("imrl-*.jsonl"))
    assert logs and all(json.loads(line)["level"] for line in logs[0].read_text(encoding="utf-8").splitlines())
