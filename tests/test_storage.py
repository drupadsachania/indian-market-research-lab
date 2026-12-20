import os
import stat

import duckdb

from imrl import storage


def test_archive_is_content_addressed_and_deduplicated(settings, con):
    a = storage.archive_raw(settings, con, source_id="nse_index_close", data=b"x,y\n1,2\n",
                            original_name="f.csv", original_url="https://example.invalid/f.csv")
    again = storage.archive_raw(settings, con, source_id="nse_index_close", data=b"x,y\n1,2\n",
                                original_name="f.csv")
    other = storage.archive_raw(settings, con, source_id="nse_index_close", data=b"x,y\n1,3\n",
                                original_name="f.csv")
    assert a == again != other
    assert con.execute("SELECT count(*) FROM raw_files").fetchone()[0] == 2
    p = storage.raw_path(settings, con, a)
    assert p.read_bytes() == b"x,y\n1,2\n"
    assert not os.stat(p).st_mode & stat.S_IWRITE  # originals are read-only


def test_archive_never_overwrites_different_content(settings, con, monkeypatch):
    fid = storage.archive_raw(settings, con, source_id="s", data=b"one", original_name="a.txt")
    path = storage.raw_path(settings, con, fid)
    # simulate an unregistered file sitting at the destination with different bytes
    con.execute("DELETE FROM raw_files")
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    path.write_bytes(b"tampered")
    try:
        storage.archive_raw(settings, con, source_id="s", data=b"one", original_name="a.txt",
                            retrieved_at_utc=con.execute("SELECT now()::TIMESTAMP").fetchone()[0])
    except FileExistsError:
        pass
    else:  # the date folder may differ; then a fresh file is written and the tampered one is untouched
        assert path.read_bytes() == b"tampered"


def test_parquet_export_roundtrip_and_rebuild(settings, con):
    con.execute("""INSERT INTO price_bars VALUES
        ('NSE_IDX:NIFTY_50', DATE '2025-12-31', 1,2,0.5,1.5,10,20,'nse_index_close','daily',NULL,
         TIMESTAMP '2026-01-01 12:00:00','unchecked','f1','0.1.0'),
        ('NSE_IDX:NIFTY_50', DATE '2026-01-02', 1,2,0.5,1.6,10,20,'nse_index_close','daily',NULL,
         TIMESTAMP '2026-01-02 12:00:00','unchecked','f2','0.1.0')""")
    out = storage.export_parquet(settings, con, "price_bars")
    assert {p.name for p in out.iterdir()} == {"year=2025", "year=2026"}
    n = duckdb.sql(f"SELECT count(*) FROM read_parquet('{out.as_posix()}/**/*.parquet', "
                   f"hive_partitioning=true)").fetchall()[0][0]
    assert n == 2
    con.execute("DELETE FROM price_bars WHERE obs_date < DATE '2026-01-01'")
    out = storage.export_parquet(settings, con, "price_bars")  # rebuilt, not appended
    assert {p.name for p in out.iterdir()} == {"year=2026"}
