from datetime import date

from imrl.coverage import coverage, weekdays_without_file
from imrl.loaders import nse_index_close as L
from tests.test_loader_nse_index_close import REAL, _archive


def test_gaps_measured_against_days_nse_published(settings, con):
    # three published days; NIFTY_IT is missing from the middle file -> one gap, never filled
    days = ["04-11-2026", "05-11-2026", "06-11-2026"]
    for d in days:
        text = REAL.replace("06-11-2026", d)
        if d == "05-11-2026":
            text = "\n".join(line for line in text.splitlines() if not line.startswith("Nifty IT,"))
        y, m, dd = d.split("-")[2], d.split("-")[1], d.split("-")[0]
        _archive(settings, con, text, date(int(y), int(m), int(dd)), name=f"{d}.csv")
    assert all(r["status"] == "loaded" for r in L.load_pending(settings, con))
    cov = {r["instrument_id"]: r for r in coverage(con)}
    assert (cov["NSE_IDX:NIFTY_50"]["bars"], cov["NSE_IDX:NIFTY_50"]["gaps"]) == (3, 0)
    assert (cov["NSE_IDX:NIFTY_IT"]["bars"], cov["NSE_IDX:NIFTY_IT"]["gaps"]) == (2, 1)
    assert con.execute("SELECT count(*) FROM price_bars WHERE instrument_id='NSE_IDX:NIFTY_IT'").fetchone()[0] == 2


def test_weekday_404s_are_reported_as_evidence(settings, con):
    con.execute("""INSERT INTO fetch_events VALUES
        ('e1','nse_index_close',DATE '2026-11-09','u','not_published',404,NULL,NULL,NULL,now()::TIMESTAMP,NULL,'t',now()::TIMESTAMP),
        ('e2','nse_index_close',DATE '2026-11-07','u','not_published',404,NULL,NULL,NULL,now()::TIMESTAMP,NULL,'t',now()::TIMESTAMP)""")
    assert weekdays_without_file(con) == [date(2026, 11, 9)]  # Saturday excluded
