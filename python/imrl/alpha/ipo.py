"""New-listing cohorts: what happened after the listing day, by segment and listing-day strength.

Entry is the close of the listing day (a price anyone could trade at); outcomes are the 1-month and
3-month returns after it minus Nifty 500 over the same sessions (`ipo_listings`, listings-v2).
Listing-day strength = close vs open on day 1, split into terciles using IN-SAMPLE listings only,
so the bucket bounds are fixed before the out-of-sample period. Standard errors are clustered by
listing month (listings in the same month share market conditions). Net = minus one delivery round
trip (fees + spread; no impact estimate, so SME costs are understated).

Missing: issue price (so no gain vs the offer), subscription, anchor lock-ins. Those need data
not yet loaded (docs/phase2_backlog.md #10)."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from imrl.alpha import costs
from imrl.patterns import stats

HORIZONS = {"1m": ("ret_1m", "bench_1m", 31), "3m": ("ret_3m", "bench_3m", 92)}


def _summ(x: np.ndarray, months: list, rt: float) -> dict:
    n = len(x)
    if n < 10 or len(set(months)) < 5:
        return {"n": n, "n_months": len(set(months))}
    r = stats.ols(x, np.ones((n, 1)), clusters=months)
    m, se = float(r.beta[0]), float(r.se[0])
    return {"n": n, "n_months": len(set(months)), "mean": m, "net": m - rt, "median": float(np.median(x)), "se": se,
            "p": float(r.p[0]), "lo": m - 1.96 * se, "hi": m + 1.96 * se, "hit": float(np.mean(x > 0)),
            "p10": float(np.quantile(x, 0.1)), "p90": float(np.quantile(x, 0.9))}


def run(con, run_id: str, split: date, cost_cfg: dict) -> dict:
    rt = costs.round_trip(cost_cfg)
    rows = con.execute("""SELECT segment, list_date, day1_ret, ret_1m, bench_1m, ret_3m, bench_3m FROM ipo_listings
                          WHERE day1_ret IS NOT NULL""").fetchall()
    out = {"bounds": {}, "current": []}
    for seg in sorted({r[0] for r in rows}):
        seg_rows = [r for r in rows if r[0] == seg]
        ins_day1 = np.array([r[2] for r in seg_rows if r[1] + timedelta(days=92) <= split])
        if len(ins_day1) < 30:
            continue
        b1, b2 = np.quantile(ins_day1, [1 / 3, 2 / 3])
        out["bounds"][seg] = (float(b1), float(b2))
        bounds_txt = f"weak < {b1:+.1%} <= middle < {b2:+.1%} <= strong"

        def bucket(d1):
            return "weak" if d1 < b1 else "middle" if d1 < b2 else "strong"
        for hname, (rc, bc, days) in HORIZONS.items():
            for sample in ("in_sample", "out_of_sample", "full"):
                for bk in ("all", "weak", "middle", "strong"):
                    sel = [r for r in seg_rows if r[3 if hname == "1m" else 5] is not None
                           and (bk == "all" or bucket(r[2]) == bk)
                           and (sample == "full" or (sample == "in_sample" and r[1] + timedelta(days=days) <= split)
                                or (sample == "out_of_sample" and r[1] > split))]
                    x = np.array([(r[3] - r[4]) if hname == "1m" else (r[5] - r[6]) for r in sel], float)
                    ok = np.isfinite(x)
                    x = x[ok]
                    months = [f"{r[1]:%Y-%m}" for r, k in zip(sel, ok) if k]
                    s = _summ(x, months, rt)
                    con.execute("INSERT INTO alpha_ipo VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                [run_id, seg, bk, bounds_txt, hname, sample, s["n"], s["n_months"], s.get("mean"), s.get("net"),
                                 s.get("median"), s.get("se"), s.get("p"), s.get("lo"), s.get("hi"), s.get("hit"),
                                 s.get("p10"), s.get("p90")])
    last = con.execute("SELECT max(list_date) FROM ipo_listings").fetchone()[0]
    if last:
        for sym, seg, d0, d1, r1 in con.execute("""SELECT symbol, segment, list_date, day1_ret, ret_1m FROM ipo_listings
                                                   WHERE list_date > ? ORDER BY list_date DESC""",
                                                [last - timedelta(days=45)]).fetchall():
            if seg in out["bounds"] and d1 is not None:
                b1, b2 = out["bounds"][seg]
                out["current"].append({"symbol": sym, "segment": seg, "list_date": d0, "day1_ret": d1,
                                       "bucket": "weak" if d1 < b1 else "middle" if d1 < b2 else "strong",
                                       "ret_1m": r1})
    return out
