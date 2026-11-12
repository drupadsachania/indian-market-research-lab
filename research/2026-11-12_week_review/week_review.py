"""Week review, Mon 9 Nov to Thu 12 Nov 2026 (descriptive; no forecasts).

Usage (from the repository root):
    uv run --no-sync python research/2026-11-12_week_review/week_review.py [--start 2026-11-09 --end 2026-11-12]

Reads only stored tables (price_bars, returns_daily, breadth_daily, regime_daily, deriv_index_daily,
significant_moves, events, ...). The week return of each series runs from the close of the last session
BEFORE --start (here the Muhurat session, Sun 8 Nov) to the --end close, and is shown only when every
session in between has a return. Writes week_review.md next to this script."""
from __future__ import annotations

import argparse
import math
from datetime import date
from pathlib import Path

from imrl import db
from imrl.config import load_settings
from imrl.events.extract import EXTRACTOR_VERSION

BROAD = ["NIFTY_50", "NIFTY_NEXT_50", "NIFTY_100", "NIFTY_500", "NIFTY_MIDCAP_150", "NIFTY_SMALLCAP_250",
         "NIFTY_MICROCAP_250", "NIFTY50_EQUAL_WEIGHT", "NIFTY100_EQUAL_WEIGHT"]
OTHER = ["GSEC_COMPOSITE", "GSEC_10Y_BENCHMARK", "RATE_1D"]


def pct(x, d=2):
    return "–" if x is None else f"{x * 100:+.{d}f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat, default=date(2026, 11, 9))
    ap.add_argument("--end", type=date.fromisoformat, default=date(2026, 11, 12))
    a = ap.parse_args()
    s = load_settings()
    con = db.connect(s, read_only=True)
    q = lambda sql, p=(): con.execute(sql, list(p)).fetchall()

    cal = [d for (d,) in q("SELECT obs_date FROM price_bars WHERE instrument_id='NSE_IDX:NIFTY_50' ORDER BY 1")]
    week = [d for d in cal if a.start <= d <= a.end]
    base = max(d for d in cal if d < a.start)
    gaps = [d for d in (date.fromordinal(o) for o in range(a.start.toordinal(), a.end.toordinal() + 1))
            if d.isoweekday() <= 5 and d not in week]
    gap_src = {d: q("SELECT string_agg(DISTINCT outcome, ', ') FROM fetch_events WHERE target_date = ?", [d])[0][0] for d in gaps}
    name = dict(q("SELECT instrument_id, name FROM instruments"))

    def rets(iid):
        return dict(q("""SELECT obs_date, arg_max(ret_log, source_id = 'nse_cm_bhavcopy') FROM returns_daily
                         WHERE instrument_id = ? AND obs_date BETWEEN ? AND ? GROUP BY 1""", [iid, a.start, a.end]))

    def week_ret(r):
        return math.expm1(sum(r[d] for d in week)) if all(d in r for d in week) else None

    def close(iid, d):
        r = q("SELECT close FROM price_bars WHERE instrument_id = ? AND obs_date = ?", [iid, d])
        return r[0][0] if r else None

    L = [f"# Week review: {a.start:%a %d %b} to {a.end:%a %d %b %Y}", "",
         "Descriptive only: what happened, from stored NSE data. No forecasts, no recommendations. Three sessions "
         "is a very short window, so most moves here are within normal weekly noise.", "",
         "## Sessions and data completeness", "",
         f"* Sessions: {', '.join(f'{d:%a %d %b}' for d in week)} ({len(week)}). Week returns run from the "
         f"{base:%a %d %b} close" + (" (the Diwali Muhurat session)." if base == date(2026, 11, 8) else ".")]
    for d in gaps:
        L.append(f"* {d:%a %d %b}: no NSE file on any source (fetch outcome: {gap_src[d]}). Treated as a market "
                 "holiday; not yet confirmed against NSE's official holiday list (not loaded).")
    for src, n in q("""SELECT source_id, count(DISTINCT obs_date) FROM price_bars WHERE obs_date = ANY(?)
                       GROUP BY 1 ORDER BY 1""", [week]):
        L.append(f"* {src}: {n}/{len(week)} sessions loaded.")
    fo = q("SELECT count(DISTINCT obs_date) FROM fo_bars WHERE obs_date = ANY(?)", [week])[0][0]
    L.append(f"* nse_fo_bhavcopy (slim F&O): {fo}/{len(week)} sessions loaded.")

    # ---- broad market
    L += ["", "## Broad market and other assets", "",
          "| Index | " + " | ".join(f"{d:%a %d}" for d in week) + " | Week | Close |", "|---|" + "---|" * (len(week) + 2)]
    for k in BROAD + OTHER:
        iid = f"NSE_IDX:{k}"
        r = rets(iid)
        L.append(f"| {name.get(iid, k)} | " + " | ".join(pct(math.expm1(r[d]) if d in r else None) for d in week)
                 + f" | **{pct(week_ret(r))}** | {close(iid, a.end) or '–':,} |")
    gold = q("""SELECT arg_max(instrument_id, obs_date) FROM cm_bar_extras WHERE symbol='GOLDBEES' AND series='EQ'""")[0][0]
    if gold:
        r = rets(gold)
        L.append(f"| GOLDBEES (gold ETF price) | " + " | ".join(pct(math.expm1(r[d]) if d in r else None) for d in week)
                 + f" | **{pct(week_ret(r))}** | {close(gold, a.end) or '–'} |")
    vix0, vix1 = close("NSE_IDX:INDIA_VIX", base), close("NSE_IDX:INDIA_VIX", a.end)
    vix_days = [close("NSE_IDX:INDIA_VIX", d) for d in week]
    L.append(f"\nIndia VIX: {vix0:.2f} at the {base:%d %b} close → " + " → ".join(f"{v:.2f}" for v in vix_days if v)
             + f" ({(vix1 / vix0 - 1) * 100:+.1f}% over the week)." if vix0 and vix1 else "")
    n50 = rets("NSE_IDX:NIFTY_50")
    ew = rets("NSE_IDX:NIFTY50_EQUAL_WEIGHT")
    if week_ret(n50) is not None and week_ret(ew) is not None:
        L.append(f"Leadership: Nifty 50 {pct(week_ret(n50))} vs its equal-weight version {pct(week_ret(ew))} "
                 f"(spread {pct((1 + week_ret(n50)) / (1 + week_ret(ew)) - 1)}: "
                 + ("larger stocks led)." if week_ret(n50) > week_ret(ew) else "the average stock did better)."))

    # ---- sectors
    sec = []
    for iid, nm in q("""SELECT instrument_id, name FROM instruments WHERE category IN ('sector','thematic')
                         AND instrument_id <> 'NSE_IDX:NIFTY_IPO'"""):
        w = week_ret(rets(iid))
        if w is not None:
            sec.append((nm, w, (1 + w) / (1 + week_ret(n50)) - 1))
    sec.sort(key=lambda x: -x[1])
    L += ["", "## Sectors (week, relative to Nifty 50)", "", "| Rank | Index | Week | vs Nifty 50 |", "|---|---|---|---|"]
    L += [f"| {i + 1} | {nm} | {pct(w)} | {pct(rel)} |" for i, (nm, w, rel) in enumerate(sec)]
    up = sum(1 for _, w, _ in sec if w > 0)
    L.append(f"\n{up} of {len(sec)} sector/thematic indices rose; dispersion (best minus worst) "
             f"{(sec[0][1] - sec[-1][1]) * 100:.1f} percentage points.")

    # ---- how unusual: week move vs every overlapping k-session move in the previous 750 sessions
    k = len(week)
    L += ["", f"## How unusual was the week? ({k}-session moves vs the previous 3 years)", "",
          f"Each week return is ranked against all overlapping {k}-session returns over the 750 sessions before "
          f"{a.start:%d %b} (with no gaps). Percentile of |move|: 50% = a typical {k}-session move, 95% = rarer than 1 in 20.", "",
          f"| Series | Week | |move| percentile | Larger past moves | n |", "|---|---|---|---|---|"]
    pick = [("NSE_IDX:NIFTY_50", "Nifty 50"), ("NSE_IDX:NIFTY_SMALLCAP_250", "Nifty Smallcap 250"),
            ("NSE_IDX:NIFTY_PSU_BANK", "Nifty PSU Bank"), ("NSE_IDX:NIFTY_BANK", "Nifty Bank"),
            ("NSE_IDX:NIFTY_IT", "Nifty IT"), ("NSE_IDX:GSEC_10Y_BENCHMARK", "10y G-Sec index")] + ([(gold, "GOLDBEES")] if gold else [])
    for iid, lab in pick:
        hist = dict(q("""SELECT obs_date, arg_max(ret_log, source_id = 'nse_cm_bhavcopy') FROM returns_daily
                         WHERE instrument_id = ? AND obs_date < ? GROUP BY 1""", [iid, a.start]))
        past = [d for d in cal if d < a.start][-750:]
        sums = [sum(hist[x] for x in past[i:i + k]) for i in range(len(past) - k + 1) if all(x in hist for x in past[i:i + k])]
        w = week_ret(rets(iid))
        if w is None or len(sums) < 100:
            L.append(f"| {lab} | {pct(w)} | – (history too short) | – | {len(sums)} |")
            continue
        lw = abs(math.log1p(w))
        larger = sum(abs(x) >= lw for x in sums)
        L.append(f"| {lab} | {pct(w)} | {1 - larger / len(sums):.1%} | {larger} | {len(sums)} |")

    # ---- breadth and regime
    L += ["", "## Breadth, volatility and regime (each session)", "",
          "| Session | Advances | Declines | A/D ratio | Nifty 50 regime | rv20 (ann.) | rv20 median (prev. 250) | Close vs 200-day avg |",
          "|---|---|---|---|---|---|---|---|"]
    for d in week:
        b = q("""SELECT advances, declines, ad_ratio FROM breadth_daily WHERE obs_date = ? ORDER BY source_id = 'nse_cm_bhavcopy' DESC LIMIT 1""", [d])
        g = q("SELECT regime, rv20, rv20_median, close / sma200 - 1 FROM regime_daily WHERE obs_date = ?", [d])
        b = b[0] if b else (None, None, None)
        g = g[0] if g else (None, None, None, None)
        L.append(f"| {d:%a %d %b} | {b[0] or '–'} | {b[1] or '–'} | {f'{b[2]:.2f}' if b[2] else '–'} | {g[0] or '–'} | "
                 f"{pct(g[1], 1) if g[1] else '–'} | {pct(g[2], 1) if g[2] else '–'} | {pct(g[3], 1)} |")
    spell = q("""SELECT min(obs_date) FROM regime_daily WHERE obs_date > (SELECT max(obs_date) FROM regime_daily
                 WHERE obs_date <= ? AND regime <> (SELECT regime FROM regime_daily WHERE obs_date = ?))""", [a.end, a.end])[0][0]
    snap = q("""SELECT dd_current, mdd_1y FROM snapshot_indices WHERE instrument_id='NSE_IDX:NIFTY_50'""")
    if spell:
        L.append(f"\nThe current regime has held since {spell:%d %b}. Regime labels are point-in-time state "
                 "descriptions (Phase 3), not forecasts; Phase 4 found no regime that predicts next-month returns out of sample.")
    if snap:
        L.append(f"Nifty 50 is {pct(snap[0][0], 1)} from its peak (snapshot as of the latest analytics run).")

    # ---- derivatives
    L += ["", "## Derivatives positioning (slim F&O: strikes within ±10% of spot, 3 nearest expiries)", "",
          "| Session | Index | PCR (nearest) | PCR (3 expiries) | Futures OI change | Basis (near month) | Days to expiry |",
          "|---|---|---|---|---|---|---|"]
    for d, u, pn, pa, oic, bas, dte in q("""SELECT obs_date, underlying, pcr_near, pcr_all, fut_oi_change, basis_near, days_to_expiry
                                            FROM deriv_index_daily WHERE obs_date = ANY(?) ORDER BY underlying, obs_date""", [week]):
        L.append(f"| {d:%a %d} | {u} | {pn:.2f} | {pa:.2f} | {oic:+,.0f} | {pct(bas)} | {dte} |")

    # ---- stocks
    L += ["", "## Notable stock moves (main board)", "",
          "Daily moves of at least max(5%, 3σ) with turnover >= ₹5 crore (σ from the previous 60 sessions), counted over the week:"]
    rows = q("""SELECT m.label, m.symbol, count(*) AS days, sum(m.ret) AS sum_ret, max(abs(m.z)) AS max_z
                FROM significant_moves m WHERE m.kind = 'stock' AND m.obs_date = ANY(?)
                GROUP BY 1, 2 ORDER BY abs(sum(m.ret)) DESC LIMIT 15""", [week])
    per_day = dict(q("SELECT obs_date, count(*) FROM significant_moves WHERE kind='stock' AND obs_date = ANY(?) GROUP BY 1", [week]))
    L.append(", ".join(f"{d:%a %d}: {per_day.get(d, 0)}" for d in week) + " stocks.")
    L += ["", "| Stock | Big-move days | Big-move days compounded | Max |z| | Same-session events (news from 11 Nov) |", "|---|---|---|---|---|"]
    for label, sym, days, sr, mz in rows:
        ev = q("""SELECT count(*), string_agg(DISTINCT e.category, ', ') FROM event_market_links l JOIN events e
                  ON e.item_id = l.item_id AND e.extractor_version = ? JOIN significant_moves m
                  ON m.instrument_id = l.instrument_id AND m.obs_date = l.session_date
                  WHERE m.symbol = ? AND l.session_date = ANY(?)""", [EXTRACTOR_VERSION, sym, week])[0]
        L.append(f"| {sym or label} | {days} | {pct(math.expm1(sr))} | {mz:.1f} | {ev[0]} {('(' + ev[1] + ')') if ev[1] else ''} |")

    # ---- news
    first = q("SELECT min(published_at_utc) FROM news_items WHERE source_id NOT LIKE 'nse_financial%'")[0][0]
    L += ["", "## News and events", "",
          f"News collection started this week (first snapshot 12 Nov; feeds reach back to {first:%d %b %H:%M} UTC), so "
          "this covers Wed 11 and Thu 12 Nov only, and publisher feeds keep only their latest items. Counts below "
          "exclude routine filings.", "",
          "| Category | Wed 11 | Thu 12 | Tone +/− (both days) |", "|---|---|---|---|"]
    for cat, a11, a12, p, n in q("""SELECT category, count(*) FILTER (session_date = DATE '2026-11-11'),
                                          count(*) FILTER (session_date = DATE '2026-11-12'),
                                          count(*) FILTER (direction = 'positive'), count(*) FILTER (direction = 'negative')
                                   FROM events WHERE extractor_version = ? AND session_date = ANY(?)
                                     AND coalesce(sentiment_model, '') NOT LIKE 'skipped%'
                                   GROUP BY 1 ORDER BY 2 + 3 DESC""", [EXTRACTOR_VERSION, week]):
        L.append(f"| {cat} | {a11} | {a12} | {p} / {n} |")
    macro = q("""SELECT n.title, e.direction FROM events e JOIN news_items n USING (item_id)
                 WHERE e.extractor_version = ? AND e.session_date = ANY(?) AND e.category IN
                 ('rbi_policy','economic_release','global_economy','geopolitics','government_policy')
                 ORDER BY n.published_at_utc""", [EXTRACTOR_VERSION, week])
    if macro:
        L += ["", "Macro, policy and global headlines (publisher feeds; tone by FinBERT, not verified):", ""]
        L += [f"* {t} ({d})" for t, d in macro[:12]]

    L += ["", "## Caveats", "",
          "* Three sessions only, so a week return of a few percent is within ordinary weekly variation for most indices.",
          "* Price indices exclude dividends; gold is the GOLDBEES market price, not spot gold.",
          "* News coverage is partial (it began on 12 Nov), and same-session events are co-occurrences, not causes.",
          "* 10 Nov is treated as a holiday because NSE published no files for it; NSE's official holiday list is not loaded yet."]
    out = Path(__file__).with_name("week_review.md")
    out.write_text("\n".join(x for x in L if x is not None) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
