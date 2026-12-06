"""Week of 30 Nov - 4 Dec 2026, and how Indian markets have moved around scheduled events since 2015.

Descriptive only: what happened, measured against history. Not a forecast, not advice.

Usage (from the repository root):
    uv run --no-sync python research/2026-12-06_week_and_event_calendar/study.py

Data:
* NSE index closes (price_bars, nse_index_close, Nov 2015 onward), cash-market returns (returns_daily).
* AMFI NAV history (raw files) for the 7 held schemes (HELD in research/2026-11-24_fund_nav_study).
* Event dates in event_dates/ (each row names its source):
  - fomc_decisions.csv: Federal Reserve statement dates (federalreserve.gov).
  - us_cpi_releases.csv: BLS CPI release dates.
  - rbi_rate_changes.csv: repo-rate changes (BIS policy-rate series, cross-checked with a second list).
    RBI hold decisions are NOT included (no reliable dated list was found), so this covers rate-change
    days only.
  - India CPI: MoSPI's rule of releasing on the 12th, after market hours. Months where the 12th was
    not an NSE session are left out (the release date then moves and is not recorded here).
  - Nifty monthly expiry: from NSE F&O bhavcopies (July 2024 onward only).
  - upcoming_calendar.csv: what is scheduled from 7 Dec 2026.

Event-to-session rule (which session first trades on the news):
* RBI: announced about 10:00 IST, during trading -> the announcement session itself. The announcement
  date is the earlier of the two sources when they differ by a day (BIS records the effective date); a
  BIS date on a non-session day maps to the last session before it.
* India CPI (16:00-17:30 IST), US CPI (19:00 IST), FOMC (23:30-00:30 IST): after NSE's close -> the
  first NSE session after the release date.
* Monthly expiry: the expiry session.

Tests (for each event type x market): is the event-session move bigger than usual (mean |return|,
one-sided), and is the average return different from usual (two-sided)? p-values by random draws of
the same number of non-event sessions (20,000 draws). Benjamini-Hochberg q-values across all tests of
each kind. With 6 event types and 7 markets, a few p < 0.05 are expected by chance.

Writes study.md next to this script."""
from __future__ import annotations

import csv
import importlib.util
import math
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np

from imrl import db
from imrl.config import load_settings

HERE = Path(__file__).parent
EV = HERE / "event_dates"
ROOT = HERE.parent.parent
spec = importlib.util.spec_from_file_location("fns", ROOT / "research/2026-11-24_fund_nav_study/fund_nav_study.py")
fns = importlib.util.module_from_spec(spec); spec.loader.exec_module(fns)

WEEK_PREV, WEEK_FROM, WEEK_TO = date(2026, 11, 27), date(2026, 11, 30), date(2026, 12, 4)
HIST_END = date(2026, 11, 27)            # event history uses sessions up to the week before this one
MARKETS = [("NSE_IDX:NIFTY_50", "Nifty 50"), ("NSE_IDX:NIFTY_BANK", "Nifty Bank"),
           ("NSE_IDX:NIFTY_SMALLCAP_250", "Smallcap 250"), ("NSE_IDX:NIFTY_ENERGY", "Energy"),
           ("NSE_IDX:NIFTY100_EQUAL_WEIGHT", "Nifty100 EW"), ("NSE_IDX:GSEC_10Y_BENCHMARK", "10Y G-Sec"),
           ("NSE_IDX:INDIA_VIX", "India VIX")]
RNG = np.random.default_rng(20261206)

# Written 2026-12-06 from the run below; the tables after it are regenerated each run.
SUMMARY = [
    "## Summary (2026-12-06)", "",
    "* **The week:** Nifty 50 +0.36%. The +2.12% Monday was followed by two down days; on Wednesday only 32% of "
    "stocks rose. Pharma/healthcare and private banks led; commodities, consumer durables, infrastructure and oil & gas "
    "fell. India VIX fell from 16.55 to 15.06. Government bond indices fell 0.2-0.3% (yields rose) going into the RBI.",
    "* **RBI, 4 Dec:** repo rate +50 bp to 6.00%, stance 'calibrated tightening', vote 5-1 (one member wanted +25 bp); "
    "RBI projects CPI 6.3% in Q3 FY27 and GDP 7.5% for FY27 (RBI press releases prid 64116/64117). Market on the day: "
    "Nifty +0.20%, Nifty Bank +1.33%, 10Y G-Sec index -0.04%, VIX -1.6%: a calm session, consistent with a hike that "
    "was largely expected.",
    "* **Your portfolio:** +0.86% for the week against Nifty 50 +0.36%; HDFC Defence +4.36% did most of the lifting. "
    "On 30 Nov the actual was +1.12% against the +0.8% to +1.1% estimated from index moves before NAVs were out.",
    "* **Event sessions since 2015:** after correcting for multiple testing (49 tests for move size, 49 for direction), the only clear result is the obvious one: "
    "the 10Y G-Sec index moves about 2.5 times its usual size on RBI rate-change days (3.1 times on hikes, falling on 7 "
    "of 9). For shares, no event type (FOMC, US CPI, India CPI, RBI changes, monthly expiry) shows moves reliably bigger "
    "than usual or a reliable direction. India VIX usually eases on the event session itself (median -1.2% after FOMC, "
    "against -0.3% on all sessions), i.e. the uncertainty is priced before and released after, but that is not "
    "statistically firm either.",
    "* **Earlier hiking cycles (2018, 2022-23):** Nifty 50 rose during both (+7.1%, +4.7%); small caps lagged during both "
    "(+1.2%, -1.9%) and then went opposite ways afterwards (-17% in 2018-19, +23% in 2023), so there is no pattern to lean on. "
    "Bond indices still gained over both cycles (+2.1%, +3.6%) because coupon income outweighed price falls. Since the "
    "first 2026 hike (7 Oct): Nifty 50 +12.8%, Nifty Bank +16.3%, Smallcap 250 +0.6%, Energy +0.3%, G-Sec +0.4-0.5%.",
    "* **What it does not cover:** RBI hold decisions (no reliable dated list found); Budget days (weekend Budget "
    "sessions are missing from the index files); expiry history only from July 2024.", ""]
N_DRAWS = 20_000


def pct(x, d=2):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:+.{d}f}%"


def d_(s):
    return datetime.strptime(s, "%Y-%m-%d").date()


def bh(ps):
    """Benjamini-Hochberg q-values, same order as ps."""
    ps = np.asarray(ps, float); n = len(ps); o = np.argsort(ps)
    q = np.empty(n); prev = 1.0
    for rank, i in reversed(list(enumerate(o, 1))):
        prev = min(prev, ps[i] * n / rank); q[i] = prev
    return q


def main():
    s = load_settings()
    con = db.connect(s, read_only=True)
    names = dict(con.execute("SELECT instrument_id, name FROM instruments WHERE source_id='nse_index_close'").fetchall())
    closes = defaultdict(dict)
    for iid, d, c in con.execute("SELECT instrument_id, obs_date, close FROM price_bars "
                                 "WHERE source_id='nse_index_close' AND close > 0").fetchall():
        closes[iid][d] = c
    cal = sorted(d for d in closes["NSE_IDX:NIFTY_50"] if d.isoweekday() <= 5)   # regular sessions
    pos = {d: i for i, d in enumerate(cal)}

    def rets(iid):   # session-to-session returns, only where both adjacent sessions exist
        ser = closes[iid]
        return {b: ser[b] / ser[a] - 1 for a, b in zip(cal, cal[1:]) if a in ser and b in ser}
    R = {iid: rets(iid) for iid in closes}

    def next_session(d):
        for c in cal:
            if c > d:
                return c

    def last_session_on_or_before(d):
        prior = [c for c in cal if c <= d]
        return prior[-1] if prior and d >= cal[0] else None

    L = ["# The week of 30 Nov - 4 Dec 2026, and the events ahead", "",
         "Descriptive only: what happened and how markets have behaved around scheduled events since 2015. "
         "Not a forecast and not advice. Event dates and their sources are in `event_dates/`.", ""] + SUMMARY

    # ---------------------------------------------------------------- 1. the week
    wk = [d for d in cal if WEEK_FROM <= d <= WEEK_TO]
    L += ["## 1. The week", "",
          f"Sessions: {', '.join(f'{d:%a %d %b}' for d in wk)}. Change from the {WEEK_PREV:%d %b} close.", "",
          "| Index | 27 Nov | 4 Dec | Week | " + " | ".join(f"{d:%a %d}" for d in wk) + " |",
          "|---|---|---|---|" + "---|" * len(wk)]
    rows = []
    for iid, ser in closes.items():
        if WEEK_PREV in ser and WEEK_TO in ser:
            rows.append((ser[WEEK_TO] / ser[WEEK_PREV] - 1, iid))
    for w, iid in sorted(rows, reverse=True):
        ser = closes[iid]
        cells = [pct(R[iid].get(d)) for d in wk]
        L.append(f"| {names.get(iid, iid)} | {ser[WEEK_PREV]:,.2f} | {ser[WEEK_TO]:,.2f} | **{pct(w)}** | " + " | ".join(cells) + " |")
    L += ["", "Debt indices: a dash means NSE's file had no value for that day or the day before (27 Nov "
          "was missing for all G-Sec and rate indices), so the week column for them is from 26 Nov if needed.", ""]
    # debt indices from their last available close before the week
    L += ["| Debt index | Last close before the week | 4 Dec | Change |", "|---|---|---|---|"]
    for iid in ["NSE_IDX:GSEC_10Y_BENCHMARK", "NSE_IDX:GSEC_4_8Y", "NSE_IDX:GSEC_8_13Y", "NSE_IDX:GSEC_15Y_PLUS",
                "NSE_IDX:GSEC_COMPOSITE", "NSE_IDX:RATE_1D"]:
        ser = closes[iid]
        before = max(d for d in ser if d < WEEK_FROM)
        if WEEK_TO in ser:
            L.append(f"| {names.get(iid, iid)} | {ser[before]:,.2f} ({before:%d %b}) | {ser[WEEK_TO]:,.2f} | {pct(ser[WEEK_TO] / ser[before] - 1)} |")
    L.append("")

    # breadth by day
    ca = defaultdict(set)
    for sym, exd in con.execute("SELECT DISTINCT symbol, ex_date FROM corporate_action_sightings "
                                "WHERE kind IN ('split','bonus') AND ex_date BETWEEN ? AND ?", [WEEK_FROM, WEEK_TO]).fetchall():
        ca[exd].add(sym)
    L += ["Breadth (NSE main board 'EQ' series; bonus/split ex-dates and flagged returns left out):", "",
          "| Session | Stocks | Up | Down | Median stock | Nifty 50 |", "|---|---|---|---|---|---|"]
    for d in wk:
        v = [(sym, r) for sym, r in con.execute(
            """SELECT i.source_symbol, r.ret_simple FROM returns_daily r JOIN instruments i USING (instrument_id)
               WHERE r.obs_date=? AND r.source_id='nse_cm_bhavcopy' AND r.quality='validated' AND i.category='eq'""", [d]).fetchall()
             if sym not in ca[d]]
        x = np.array([r for _, r in v])
        L.append(f"| {d:%a %d %b} | {len(x)} | {np.mean(x > 0):.0%} | {np.mean(x < 0):.0%} | {pct(float(np.median(x)))} | {pct(R['NSE_IDX:NIFTY_50'].get(d))} |")
    L.append("")

    # ---------------------------------------------------------------- 2. funds
    navs = fns.load_navs(con, s, set(fns.HELD))
    L += ["## 2. Your funds this week (actual NAVs from AMFI)", "",
          "Each cell is that session's NAV change (NAV dated that day). Your app shows each one a day later.", "",
          "| Fund | Weight | " + " | ".join(f"{d:%a %d}" for d in wk) + " | Week |", "|---|---|" + "---|" * len(wk) + "---|"]
    port = defaultdict(float); wsum = defaultdict(float); port_wk = 0.0; wk_w = 0.0
    for code, (nm, kind, w) in fns.HELD.items():
        f = navs.get(code, {})
        cells = []
        for d in wk:
            prev = cal[pos[d] - 1]
            r = f[d] / f[prev] - 1 if d in f and prev in f else None
            if r is not None:
                port[d] += w * r; wsum[d] += w
            cells.append(pct(r))
        wr = f[WEEK_TO] / f[WEEK_PREV] - 1 if WEEK_TO in f and WEEK_PREV in f else None
        if wr is not None:
            port_wk += w * wr; wk_w += w
        L.append(f"| {nm} | {w:.1%} | " + " | ".join(cells) + f" | {pct(wr)} |")
    L.append("| **Your portfolio** | 100% | " + " | ".join(pct(port[d] / wsum[d]) if wsum[d] else "–" for d in wk)
             + f" | **{pct(port_wk / wk_w) if wk_w else '–'}** |")
    L += ["", f"Nifty 50 over the same week: {pct(closes['NSE_IDX:NIFTY_50'][WEEK_TO] / closes['NSE_IDX:NIFTY_50'][WEEK_PREV] - 1)}. "
          "On 30 Nov the estimate made from index moves (before NAVs were out) was +0.8% to +1.1% for the portfolio; "
          f"the actual was {pct(port[WEEK_FROM] / wsum[WEEK_FROM]) if wsum[WEEK_FROM] else '–'}.", ""]

    # ---------------------------------------------------------------- 3. event sets
    events: dict[str, list[date]] = {}
    with open(EV / "fomc_decisions.csv", encoding="utf-8") as fh:
        rows_ = list(csv.DictReader(fh))
    events["FOMC decision (scheduled)"] = [next_session(d_(r["date"])) for r in rows_ if r["kind"] == "scheduled"]
    with open(EV / "us_cpi_releases.csv", encoding="utf-8") as fh:
        events["US CPI release"] = [next_session(d_(r["release_date"])) for r in csv.DictReader(fh)]
    rbi = []
    with open(EV / "rbi_rate_changes.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            b = d_(r["bis_effective_date"])
            bb = r["bankbazaar_date"]
            ann = d_(bb) if len(bb) == 10 and 0 <= (b - d_(bb)).days <= 1 else b
            sess = last_session_on_or_before(ann)
            if sess:
                rbi.append((sess, int(r["change_bp"]), r["kind"]))
    events["RBI rate change"] = [d for d, *_ in rbi]
    events["RBI hike"] = [d for d, bp, _ in rbi if bp > 0]
    events["RBI cut"] = [d for d, bp, _ in rbi if bp < 0]
    ind_cpi = []
    for y in range(2015, 2027):
        for m in range(1, 13):
            d12 = date(y, m, 12)
            if d12 in pos and d12 <= HIST_END:
                ind_cpi.append(cal[pos[d12] + 1])
    events["India CPI release (12th)"] = ind_cpi
    exp = sorted({e for (e,) in con.execute(
        "SELECT DISTINCT expiry FROM fo_bars WHERE underlying='NIFTY' AND instrument_type = 'IDF'").fetchall()})
    monthly = {}
    for e in exp:
        monthly[(e.year, e.month)] = max(monthly.get((e.year, e.month), e), e)
    events["Nifty monthly expiry"] = [e for e in monthly.values() if e in pos and e <= HIST_END]
    for k in events:
        events[k] = sorted({d for d in events[k] if d and d in pos and cal[0] < d <= HIST_END})

    # ---------------------------------------------------------------- 4. tests
    def test(dates, iid):
        r = R[iid]
        ev = np.array([r[d] for d in dates if d in r])
        base_days = [d for d in r if d <= HIST_END and d not in set(dates)]
        base = np.array([r[d] for d in base_days])
        if len(ev) < 5 or len(base) < 100:
            return None
        k = len(ev)
        idx = RNG.integers(0, len(base), size=(N_DRAWS, k))
        draws = base[idx]
        m_abs = np.abs(ev).mean(); d_abs = np.abs(draws).mean(axis=1)
        p_abs = (np.sum(d_abs >= m_abs) + 1) / (N_DRAWS + 1)
        m = ev.mean(); dm = draws.mean(axis=1) - base.mean()
        p_mean = (np.sum(np.abs(dm) >= abs(m - base.mean())) + 1) / (N_DRAWS + 1)
        return dict(n=k, ratio=m_abs / np.abs(base).mean(), mean=m, base_mean=base.mean(), up=float(np.mean(ev > 0)),
                    base_up=float(np.mean(base > 0)), p_abs=p_abs, p_mean=p_mean, med=float(np.median(ev)))

    res = []
    for ev_name, dates in events.items():
        for iid, mname in MARKETS:
            t = test(dates, iid)
            if t:
                res.append((ev_name, mname, t))
    qa = bh([t["p_abs"] for *_, t in res]); qm = bh([t["p_mean"] for *_, t in res])

    L += ["## 3. How markets have moved on scheduled event sessions (Nov 2015 - 27 Nov 2026)", "",
          "Event sessions in the history:", ""]
    for k, v in events.items():
        L.append(f"* **{k}:** {len(v)} sessions ({v[0]} to {v[-1]})" if v else f"* **{k}:** none")
    L += ["", "*Size* = average absolute move on event sessions divided by the average on all other sessions "
          "(1.30 = moves 30% bigger than usual). *Avg* = average return on event sessions (for VIX, the average "
          "% change in the VIX level). q = false-discovery-adjusted p (below 0.10 is worth noting; above it, "
          "treat as noise).", ""]
    for ev_name in events:
        sub = [(i, mname, t) for i, (e, mname, t) in enumerate(res) if e == ev_name]
        if not sub:
            continue
        L += [f"### {ev_name}", "", "| Market | n | Size vs usual (q) | Avg on event (usual) | Up share (usual) | Avg q |",
              "|---|---|---|---|---|---|"]
        for i, mname, t in sub:
            flag_a = " **" if qa[i] < 0.10 else ""
            flag_m = " **" if qm[i] < 0.10 else ""
            L.append(f"| {mname} | {t['n']} | {t['ratio']:.2f} (q {qa[i]:.2f}){flag_a} | {pct(t['mean'])} ({pct(t['base_mean'])}) | "
                     f"{t['up']:.0%} ({t['base_up']:.0%}) | {qm[i]:.2f}{flag_m} |")
        L.append("")

    # VIX run-up into events
    vix = closes["NSE_IDX:INDIA_VIX"]
    L += ["### India VIX into and out of events", "",
          "VIX change over the 5 sessions before the event session, and on the event session itself (median, "
          "against the median of the same windows on all sessions).", "",
          "| Event | n | 5 sessions before | Event session |", "|---|---|---|---|"]
    allpre = [vix[cal[i - 1]] / vix[cal[i - 6]] - 1 for i in range(6, len(cal)) if cal[i] <= HIST_END and all(c in vix for c in (cal[i - 1], cal[i - 6]))]
    allday = [R["NSE_IDX:INDIA_VIX"][d] for d in R["NSE_IDX:INDIA_VIX"] if d <= HIST_END]
    L.append(f"| All sessions | {len(allday)} | {pct(float(np.median(allpre)))} | {pct(float(np.median(allday)))} |")
    for ev_name, dates in events.items():
        pre = [vix[cal[pos[d] - 1]] / vix[cal[pos[d] - 6]] - 1 for d in dates if pos[d] >= 6 and cal[pos[d] - 1] in vix and cal[pos[d] - 6] in vix]
        day = [R["NSE_IDX:INDIA_VIX"][d] for d in dates if d in R["NSE_IDX:INDIA_VIX"]]
        if day:
            L.append(f"| {ev_name} | {len(day)} | {pct(float(np.median(pre)))} | {pct(float(np.median(day)))} |")
    L.append("")

    # RBI decision-by-decision
    L += ["### Every RBI rate change: the announcement session", "",
          "| Session | Change | Nifty 50 | Nifty Bank | Smallcap 250 | 10Y G-Sec | VIX |", "|---|---|---|---|---|---|---|"]
    for d, bp, kind in rbi:
        L.append(f"| {d} {'(off-cycle)' if kind == 'unscheduled' else ''} | {bp:+d} bp | " + " | ".join(
            pct(R[i].get(d)) for i in ["NSE_IDX:NIFTY_50", "NSE_IDX:NIFTY_BANK", "NSE_IDX:NIFTY_SMALLCAP_250",
                                       "NSE_IDX:GSEC_10Y_BENCHMARK", "NSE_IDX:INDIA_VIX"]) + " |")
    L += ["", "The 4 Dec 2026 row is this week's decision (not part of the history tests above).", ""]

    # ---------------------------------------------------------------- 5. hiking cycles
    def window(a, b, iid):
        ser = closes[iid]
        a_ = max((d for d in ser if d <= a), default=None); b_ = max((d for d in ser if d <= b), default=None)
        return ser[b_] / ser[a_] - 1 if a_ and b_ and a_ != b_ else None
    cyc = [("2018 hikes", date(2018, 6, 5), date(2018, 8, 1)),
           ("2022-23 hikes", date(2022, 5, 3), date(2023, 2, 8)),
           ("2026 hikes so far", date(2026, 10, 6), WEEK_TO)]
    mk = [("NSE_IDX:NIFTY_50", "Nifty 50"), ("NSE_IDX:NIFTY_BANK", "Bank"), ("NSE_IDX:NIFTY_SMALLCAP_250", "Smallcap 250"),
          ("NSE_IDX:NIFTY_ENERGY", "Energy"), ("NSE_IDX:GSEC_10Y_BENCHMARK", "10Y G-Sec"), ("NSE_IDX:GSEC_4_8Y", "4-8Y G-Sec"),
          ("NSE_IDX:RATE_1D", "Overnight rate")]
    L += ["## 4. Earlier RBI hiking cycles (index total change, not annualised)", "",
          "From the close before the first hike to the day of the last hike, then the 6 months (126 sessions) after the last hike.", "",
          "| Window | " + " | ".join(n for _, n in mk) + " |", "|---|" + "---|" * len(mk)]
    for lab, a, b in cyc:
        L.append(f"| {lab}: {a} to {b} | " + " | ".join(pct(window(a, b, i), 1) for i, _ in mk) + " |")
        if b < HIST_END:
            b2 = cal[min(pos[last_session_on_or_before(b)] + 126, len(cal) - 1)]
            L.append(f"| … then 6 months to {b2} | " + " | ".join(pct(window(b, b2, i), 1) for i, _ in mk) + " |")
    L += ["", "Two earlier cycles are far too few to generalise from; they show what happened, not what will.", ""]

    # ---------------------------------------------------------------- 6. calendar
    L += ["## 5. Scheduled events from 7 Dec 2026", "",
          "*Reaction session* = the first NSE session that can trade on it (releases after 15:30 IST move to the next session).", "",
          "| Date | Event | Reaction session | Status | Source |", "|---|---|---|---|---|"]
    with open(EV / "upcoming_calendar.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            L.append(f"| {r['date']} | {r['event']} | {r['reaction_session'] or '–'} | {r['status']} | {r['source']} |")
    L.append("")

    out = HERE / "study.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
