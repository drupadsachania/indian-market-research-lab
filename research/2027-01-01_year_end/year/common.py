"""Shared helpers for the 2026 year review. Opens ONLY the frozen copy, read-only."""
import datetime as dt, json, math, os
import duckdb, numpy as np
DB = "C:/Users/Drupad/AppData/Local/Temp/claude/s/195818588389/scratchpad/frozen.duckdb"
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.dirname(DB)
Y0, Y1 = dt.date(2025, 12, 31), dt.date(2026, 12, 24)
def con():
    return duckdb.connect(DB, read_only=True, config={"threads": 3, "memory_limit": "4GB"})
def save(part, obj):
    """Store one section in year_2026.json."""
    p = os.path.join(HERE, "year_2026.json")
    d = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    d[part] = obj
    json.dump(d, open(p, "w", encoding="utf-8"), indent=1, default=clean, ensure_ascii=False)
def clean(x):
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, (dt.date, dt.datetime)): return x.isoformat()[:10]
    if isinstance(x, np.ndarray): return x.tolist()
    return str(x)
def series(c, iid):
    """(dates, close) of an index, every session stored."""
    r = c.execute("SELECT obs_date, close, high, low FROM price_bars WHERE instrument_id=? AND close>0 ORDER BY 1", [iid]).fetchall()
    return [x[0] for x in r], np.array([x[1] for x in r]), np.array([x[2] or np.nan for x in r], float), np.array([x[3] or np.nan for x in r], float)
def maxdd(dates, px):
    pk = np.maximum.accumulate(px); dd = px / pk - 1; j = int(dd.argmin()); i = int(px[:j + 1].argmax())
    return float(dd[j]), dates[i], dates[j]
