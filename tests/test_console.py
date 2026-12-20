"""Research console: indicator maths vs numpy/hand values, graceful empty state, script-safe embedding."""
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from imrl import console, dashboard


def test_indicators_match_reference_and_respect_gaps():
    rng = np.random.default_rng(4)
    c = list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 260))))
    c[100] = None                                                          # one missing session
    I = console.indicators(c)
    arr = np.array([np.nan if v is None else v for v in c])
    assert I["sma50"][259] == pytest.approx(arr[210:260].mean(), abs=0.01)
    assert I["sma50"][120] is None and I["sma50"][160] is not None        # window containing the gap -> None
    r = np.diff(np.log(arr))
    assert I["rv20"][259] == pytest.approx(np.std(r[-20:], ddof=1) * math.sqrt(252), abs=1e-4)
    assert I["rv20"][110] is None                                           # gap inside the 20 returns
    peak = np.nanmax(arr[:260])
    assert I["dd"][259] == pytest.approx(arr[259] / peak - 1, abs=1e-4)
    assert I["dd"][100] is None


def test_ewma_seed_and_update():
    c = [100.0 * math.exp(0.01 * k * (-1) ** k) for k in range(30)]
    r = [math.log(c[i] / c[i - 1]) for i in range(1, 30)]
    var = sum(x * x for x in r[:20]) / 20
    for x in r[20:]:
        var = 0.94 * var + 0.06 * x * x
    I = console.indicators(c)
    assert I["ewma"][20] is None and I["ewma"][29] == pytest.approx(math.sqrt(var * 252), abs=1e-4)


def test_console_builds_before_any_analytics(con):
    R = console.collect(con, ["2026-11-12"], {"NSE_IDX:NIFTY_50": {"name": "Nifty 50", "group": "Broad market", "closes": [1.0]}})
    assert set(R) >= {"ind", "notes"} and "patterns" not in R and "events" not in R


def test_headline_cannot_break_out_of_the_script(settings, con):
    from imrl.events.extract import EXTRACTOR_VERSION
    con.execute("""INSERT INTO news_items VALUES ('i1', 'et_markets', '</script><script>alert(1)</script>', NULL, NULL, NULL,
                   TIMESTAMP '2026-11-12 04:00:00', 'second', NULL, TIMESTAMP '2026-11-12 05:00:00', 'f', '1')""")
    con.execute("""INSERT INTO events VALUES ('i1', ?, 'other', NULL, DATE '2026-11-12', 'publication', DATE '2026-11-12',
                   'et_markets', 'secondary', NULL, NULL, NULL, NULL, 'unavailable: test', 'unclear', 'low', 'test',
                   TIMESTAMP '2026-11-12 05:00:00')""", [EXTRACTOR_VERSION])
    page = Path(dashboard.write(settings, con)).read_text(encoding="utf-8")
    assert "<script>alert(1)" not in page
    raw = re.search(r"const R = (\{.*?\});\n", page, re.S).group(1)
    R = json.loads(raw)                                                    # < is plain JSON
    assert R["events"][0]["t"] == "</script><script>alert(1)</script>"   # intact once parsed, inert in the page
