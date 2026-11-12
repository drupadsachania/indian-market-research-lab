import os

import pytest

from imrl import db


def test_compact_preserves_every_row_and_keeps_backup(settings, con):
    con.execute("""INSERT INTO price_bars SELECT 'NSE_IDX:NIFTY_50', DATE '2020-01-01' + i::INT, 1,1,1,1,0,0,
                   'nse_index_close','daily',NULL,TIMESTAMP '2026-01-01','validated','f','0.1.0' FROM range(5000) t(i)""")
    con.execute("DELETE FROM price_bars WHERE obs_date > DATE '2020-03-01'")   # leaves free blocks behind
    before = db.table_counts(con)
    con.close()
    r = db.compact(settings)
    assert os.path.exists(r["backup"])
    with db.connect(settings) as c:
        assert db.table_counts(c) == before
        assert db.current_version(c) == db.SCHEMA_VERSION
    with pytest.raises(FileExistsError):   # never overwrites an existing backup
        db.compact(settings)
