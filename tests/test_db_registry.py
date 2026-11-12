import pytest

from imrl import db, registry
from tests.conftest import FIXTURES, REPO


def test_migrate_is_idempotent(settings):
    c = db.connect(settings)
    assert db.migrate(c) == db.SCHEMA_VERSION
    assert db.migrate(c) == db.SCHEMA_VERSION
    assert c.execute("SELECT count(*) FROM schema_version").fetchone()[0] == len(db.MIGRATIONS)
    assert {"price_bars", "observations", "raw_files", "job_runs", "quality_issues",
            "instruments", "sources", "source_checks", "fetch_events"} <= set(db.table_counts(c))
    c.close()


def test_duckdb_memory_limit_applied(con):
    limit = con.execute("SELECT current_setting('memory_limit')").fetchone()[0]
    assert limit.replace(" ", "").upper().startswith(("2.0GIB", "1.8GIB", "1.9GIB", "2GB", "1.8GB", "1.9GB"))


def test_real_registry_loads(con):
    statuses = dict(con.execute("SELECT source_id, status FROM sources").fetchall())
    assert statuses["nse_index_close"] == "automatable"
    assert statuses["rbi_website"] == "blocked"
    assert con.execute("SELECT count(*) FROM instruments").fetchone()[0] >= 30


def test_instrument_symbols_exist_in_real_nse_file():
    """Every NSE index in the master must match a name in NSE's own file, verbatim."""
    names = {line.split(",")[0] for line in
             (FIXTURES / "nse_ind_close_all_06112026.csv").read_text().splitlines()[1:]}
    rows = registry.parse_instruments(REPO / "config" / "instruments.yaml")
    missing = [r["source_symbol"] for r in rows if r["source_id"] == "nse_index_close"
               and r["source_symbol"] not in names]
    assert missing == []


@pytest.mark.parametrize("bad, msg", [
    ("instruments:\n  - {id: A, source_symbol: a, asset_class: equity_index, currency: INR, frequency: daily}\n"
     "  - {id: A, source_symbol: b, asset_class: equity_index, currency: INR, frequency: daily}\n", "duplicate"),
    ("instruments:\n  - {id: A, source_symbol: a, asset_class: crypto, currency: INR, frequency: daily}\n",
     "asset_class"),
    ("instruments:\n  - {id: A, source_symbol: a, asset_class: equity_index, currency: INR, frequency: hourly}\n",
     "frequency"),
    ("instruments:\n  - {id: A, asset_class: equity_index, currency: INR, frequency: daily}\n", "source_symbol"),
])
def test_instrument_master_rejects_bad_entries(tmp_path, bad, msg):
    p = tmp_path / "i.yaml"
    p.write_text(bad)
    with pytest.raises(registry.RegistryError, match=msg):
        registry.parse_instruments(p)


def test_source_registry_rejects_inconsistent_status(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("sources:\n  - {id: x, name: X, method: m, expected_frequency: daily, "
                 "automatable: false, status: automatable}\n")
    with pytest.raises(registry.RegistryError, match="automatable"):
        registry.parse_sources(p)
