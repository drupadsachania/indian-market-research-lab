import json
import re
from datetime import date
from pathlib import Path

from imrl import dashboard
from imrl.loaders import nse_index_close as L
from tests.test_loader_nse_index_close import REAL, _archive


def test_dashboard_embeds_real_data_offline(settings, con):
    for d in ("05-11-2026", "06-11-2026"):
        dd, mm, yy = d.split("-")
        _archive(settings, con, REAL.replace("06-11-2026", d), date(int(yy), int(mm), int(dd)), name=f"{d}.csv")
    assert all(r["status"] == "loaded" for r in L.load_pending(settings, con))
    page = Path(dashboard.write(settings, con)).read_text(encoding="utf-8")

    assert "<script src" not in page and "Plotly" in page                  # no external scripts: works offline
    payload = json.loads(re.search(r"const D = (\{.*?\});\n", page, re.S).group(1))
    assert payload["dates"] == ["2026-11-05", "2026-11-06"]
    n50 = payload["series"]["NSE_IDX:NIFTY_50"]
    assert n50["closes"] == [25030.35, 25030.35] and n50["group"] == "Broad market"
    assert payload["series"]["NSE_IDX:INDIA_VIX"]["group"] == "Volatility"
    assert payload["heat"]["sessions"] == [2]
    assert "+0.00%" in page                                                 # session-to-session change rendered
    assert "<script>alert" not in page                                      # names are escaped
