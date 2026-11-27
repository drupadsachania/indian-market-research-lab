"""Week of 23-27 Nov 2026, the forward baskets, the user's funds, and what "low risk, moderate return"
has actually meant in Indian data. Descriptive only: history of groups and asset classes, not advice.

Usage (from the repository root):
    uv run --no-sync python research/2026-11-27_week_and_low_risk/study.py

Data: NSE index closes (price_bars), GOLDBEES (bhavcopy), locked alpha baskets, AMFI NAV history
(raw files, 18 May to latest). Writes study.md next to this script.

Definitions
* CAGR = (end / start)^(1 / years) - 1 over the whole history of the series.
* Volatility = standard deviation of daily returns x sqrt(250).
* Max drawdown = largest fall from a previous peak; "longest under water" = sessions from that peak
  until the series first regains it (or "not yet").
* Worst 1 year = lowest return over any 250-session window; "1y windows < 0" = share of those
  windows with a loss. These say what holding for a year has looked like, at worst and typically.
* Mixes rebalance daily to fixed weights (an approximation of a periodically rebalanced portfolio).
* G-Sec and overnight indices include interest (total return). Equity indices are PRICE indices,
  so equity figures miss dividends (about 1-1.5% a year)."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np

from imrl import db
from imrl.config import load_settings

WEEK_START, WEEK_END = date(2026, 11, 23), date(2026, 11, 27)
HELD = {"147944": ("Bandhan Small Cap", 0.3444), "148610": ("HDFC Dividend Yield", 0.1939),
        "151751": ("HDFC Defence", 0.0870), "152726": ("ICICI Pru Energy Opp.", 0.1312),
        "152046": ("Mahindra Manulife Business Cycle", 0.1575), "101802": ("ICICI Pru Floating Interest", 0.0840),
        "146062": ("DSP Overnight", 0.0020)}
ASSETS = [("Cash: overnight rate", "NSE_IDX:RATE_1D"), ("G-Sec 4-8 yr", "NSE_IDX:GSEC_4_8Y"),
          ("G-Sec composite", "NSE_IDX:GSEC_COMPOSITE"), ("G-Sec 10 yr", "NSE_IDX:GSEC_10Y_BENCHMARK"),
          ("G-Sec 15 yr+", "NSE_IDX:GSEC_15Y_PLUS"), ("Nifty 50 (price)", "NSE_IDX:NIFTY_50"),
          ("Nifty 500 (price)", "NSE_IDX:NIFTY_500"), ("Midcap 150 (price)", "NSE_IDX:NIFTY_MIDCAP_150"),
          ("Smallcap 250 (price)", "NSE_IDX:NIFTY_SMALLCAP_250"), ("Nifty Energy (price)", "NSE_IDX:NIFTY_ENERGY"),
          ("Gold (GOLDBEES ETF)", "NSE:EQ:INF204KB17I5")]
MIXES = [("90% G-Sec 4-8 yr / 10% Nifty 50", {"NSE_IDX:GSEC_4_8Y": 0.9, "NSE_IDX:NIFTY_50": 0.1}),
         ("80 / 20", {"NSE_IDX:GSEC_4_8Y": 0.8, "NSE_IDX:NIFTY_50": 0.2}),
         ("65 / 35", {"NSE_IDX:GSEC_4_8Y": 0.65, "NSE_IDX:NIFTY_50": 0.35}),
         ("50 / 50", {"NSE_IDX:GSEC_4_8Y": 0.5, "NSE_IDX:NIFTY_50": 0.5}),
         ("70% G-Sec 4-8 / 20% Nifty 50 / 10% gold (from 2021)", {"NSE_IDX:GSEC_4_8Y": 0.7, "NSE_IDX:NIFTY_50": 0.2,
                                                                 "NSE:EQ:INF204KB17I5": 0.1})]
CATEGORIES = [  # (label, keyword set, [alternative keyword set ...]): any set whose words all appear matches.
    # AMFI uses both SEBI names ("Short Duration Fund") and older ones ("Short Term Fund"; "Ultra Short to
    # Short Term Fund" is taken as Low Duration).
    ("Overnight", ["overnight"]), ("Liquid", ["liquid"]), ("Money Market", ["money market"]),
    ("Ultra Short Duration", ["ultra short duration"], ["ultra short term fund"]),
    ("Low Duration", ["low duration"], ["ultra short to short term"]),
    ("Floating Rate", ["floating"]), ("Short Duration", ["short duration"], ["short term fund"]),
    ("Banking & PSU", ["banking and psu"]),
    ("Corporate Bond", ["corporate bond"]), ("Gilt", ["gilt"]), ("Dynamic Bond", ["dynamic bond"]),
    ("Arbitrage", ["arbitrage"]), ("Conservative Hybrid", ["conservative hybrid"]), ("Equity Savings", ["equity savings"]),
    ("Balanced Advantage", ["balanced advantage"]), ("Multi Asset", ["multi asset"]),
    ("Aggressive Hybrid", ["aggressive hybrid"]), ("Large Cap", ["large cap"]), ("Flexi Cap", ["flexi cap"]),
    ("Mid Cap", ["mid cap"]), ("Small Cap", ["small cap"]), ("Sectoral/Thematic", ["thematic"]),
    ("Gold ETF", ["gold etf"])]


def pct(x, d=1):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x * 100:+.{d}f}%"


def stats(levels: list[tuple[date, float]]) -> dict:
    d = [a for a, _ in levels]
    v = np.array([b for _, b in levels], float)
    r = v[1:] / v[:-1] - 1
    yrs = (d[-1] - d[0]).days / 365.25
    peak = np.maximum.accumulate(v)
    dd = v / peak - 1
    k = int(dd.argmin())
    p = int(np.flatnonzero(v[:k + 1] == peak[k])[-1])
    rec = np.flatnonzero(v[k:] >= peak[k])
    under = (k + int(rec[0]) - p) if len(rec) else None
    w = 250
    y1 = v[w:] / v[:-w] - 1 if len(v) > w else np.array([])
    return {"from": d[0], "cagr": (v[-1] / v[0]) ** (1 / yrs) - 1 if yrs > 0 else float("nan"),
            "vol": float(np.std(r, ddof=1) * math.sqrt(250)), "mdd": float(dd.min()), "mdd_at": d[k],
            "under": under, "worst1y": float(y1.min()) if len(y1) else float("nan"),
            "neg1y": float(np.mean(y1 < 0)) if len(y1) else float("nan")}


def norm_cat(line: str) -> str:
    m = re.search(r"\((.*)\)", line)
    s = (m.group(1) if m else line).lower()
    return s.split(" - ", 1)[-1].replace("’", "'")


def main():
    s = load_settings()
    con = db.connect(s, read_only=True)
    q = lambda sql, p=(): con.execute(sql, list(p)).fetchall()
    L = ["# Week of 23-27 Nov 2026: where the research stands, your funds, and low-risk options in the data", "",
         "Descriptive history only. Nothing here is a recommendation; it is evidence to weigh.", ""]

    # ---------------------------------------------------------------- 1. the week
    names = dict(q("SELECT instrument_id, name FROM instruments"))
    prev = q("SELECT max(obs_date) FROM price_bars WHERE instrument_id='NSE_IDX:NIFTY_50' AND obs_date < ?", [WEEK_START])[0][0]
    last = q("SELECT max(obs_date) FROM price_bars WHERE instrument_id='NSE_IDX:NIFTY_50'")[0][0]
    wk = q("""SELECT i.instrument_id, i.category, a.close, b.close FROM instruments i
              JOIN price_bars a ON a.instrument_id = i.instrument_id AND a.obs_date = ?
              JOIN price_bars b ON b.instrument_id = i.instrument_id AND b.obs_date = ?
              WHERE i.source_id = 'nse_index_close'""", [prev, last])
    wk = sorted(((iid, cat, c1 / c0 - 1) for iid, cat, c0, c1 in wk), key=lambda x: -x[2])
    sess = [d for (d,) in q("SELECT obs_date FROM price_bars WHERE instrument_id='NSE_IDX:NIFTY_50' AND obs_date > ? ORDER BY 1", [prev])]
    L += [f"## 1. The week ({prev} close to {last} close, {len(sess)} sessions; 24 Nov was a market holiday)", "",
          "| Index | Week |", "|---|---|"]
    keep = ["NSE_IDX:NIFTY_50", "NSE_IDX:NIFTY_500", "NSE_IDX:NIFTY_MIDCAP_150", "NSE_IDX:NIFTY_SMALLCAP_250",
            "NSE_IDX:NIFTY50_EQUAL_WEIGHT", "NSE_IDX:GSEC_10Y_BENCHMARK", "NSE_IDX:INDIA_VIX"]
    for iid, cat, r in wk:
        if iid in keep:
            L.append(f"| {names[iid]} | {pct(r, 2)} |")
    sect = [x for x in wk if x[1] in ("sector", "thematic")]
    L += ["", "Best sectors: " + ", ".join(f"{names[i]} {pct(r, 2)}" for i, _, r in sect[:3]) +
          ". Worst: " + ", ".join(f"{names[i]} {pct(r, 2)}" for i, _, r in sect[-3:]) + ".", ""]
    br = q("SELECT obs_date, advances, declines FROM breadth_daily WHERE obs_date > ? ORDER BY 1", [prev])
    L += ["Breadth (main board, advances / declines): " + ", ".join(f"{d:%a %d} {a}/{b}" for d, a, b in br) + ".", ""]

    # ---------------------------------------------------------------- 2. the research
    L += ["## 2. Where the research stands", ""]
    ver = q("""SELECT status, count(*) FROM alpha_verdicts WHERE run_id = (SELECT run_id FROM alpha_runs ORDER BY run_at_utc DESC LIMIT 1)
               GROUP BY 1 ORDER BY 2 DESC""")
    L += ["* Signals (42 pre-registered tests, net of costs): " + ", ".join(f"{s_} {n}" for s_, n in ver) +
          ". No signal is validated out of sample.", ""]
    bk = q("""SELECT b.signal_date, b.evidence_level, o.entry_date, o.exit_date, o.basket_ret, o.universe_ret, o.bench_ret, o.net_excess
              FROM alpha_baskets b JOIN alpha_basket_outcomes o USING (basket_id) ORDER BY 1, 2""")
    L += ["Locked forward baskets, scored (equal-weight, 30 names, one week; net = vs the equal-weight universe after "
          "turnover cost):", "", "| Signal date | Basket | Held | Basket | Universe | Nifty 500 | Net excess |",
          "|---|---|---|---|---|---|---|"]
    for sd, lvl, en, ex, b, u, n500, net in bk:
        L.append(f"| {sd} | {lvl} | {en} → {ex} | {pct(b, 2)} | {pct(u, 2)} | {pct(n500, 2)} | {pct(net, 2)} |")
    L += ["", f"{len(bk)} baskets scored. One basket a week means a year before the forward record can separate skill "
          "from luck; until then these are anecdotes.", ""]

    # ---------------------------------------------------------------- AMFI NAVs
    navs: dict[str, dict[date, float]] = defaultdict(dict)
    meta: dict[str, tuple[str, str]] = {}
    for (rel,) in q("SELECT local_path FROM raw_files WHERE source_id = 'amfi_nav_history'"):
        cat = ""
        with open(s.root / rel, encoding="latin-1") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if line.startswith(("Open Ended", "Close Ended", "Interval")):
                    cat = norm_cat(line)
                    continue
                p = line.split(";")
                if len(p) < 8 or not p[0].isdigit():
                    continue
                code = p[0]
                is_held = code in HELD
                if not is_held and not ("direct" in p[2].lower() and "growth" in p[3].lower()):
                    continue
                try:
                    navs[code][datetime.strptime(p[7].strip(), "%d-%b-%Y").date()] = float(p[6])
                except ValueError:
                    continue
                meta[code] = (p[1].strip(), cat)
    nav_last = max(max(v) for k, v in navs.items() if k in HELD)

    # ---------------------------------------------------------------- 3. your funds
    L += [f"## 3. Your funds (AMFI NAV, latest {nav_last})", "",
          "| Fund | Weight | This week | Since 18 May | Volatility | Worst day | Max drawdown (since May) |",
          "|---|---|---|---|---|---|---|"]
    port_r = defaultdict(float)
    for code, (nm, w) in HELD.items():
        v = navs[code]
        ds = sorted(v)
        p0 = max(d for d in ds if d < WEEK_START)
        st = stats([(d, v[d]) for d in ds])
        r = np.array([v[b] / v[a] - 1 for a, b in zip(ds, ds[1:])])
        for a, b in zip(ds, ds[1:]):
            port_r[b] += w * (v[b] / v[a] - 1)
        L.append(f"| {nm} | {w:.0%} | {pct(v[ds[-1]] / v[p0] - 1, 2)} | {pct(v[ds[-1]] / v[ds[0]] - 1)} | "
                 f"{st['vol']:.1%} | {pct(float(r.min()), 2)} | {pct(st['mdd'])} |")
    pd_ = sorted(port_r)
    lvl = np.cumprod([1 + port_r[d] for d in pd_])
    pst = stats(list(zip(pd_, lvl)))
    L += [f"| **Portfolio (weights of 23 Nov)** | 100% | {pct(lvl[-1] / lvl[[i for i, d in enumerate(pd_) if d < WEEK_START][-1]] - 1, 2)} | "
          f"{pct(lvl[-1] - 1)} | {pst['vol']:.1%} | {pct(min(port_r.values()), 2)} | {pct(pst['mdd'])} |", "",
          f"About {sum(w for c, (n, w) in HELD.items() if c not in ('101802', '146062')):.0%} of the portfolio is equity funds "
          "(small cap, energy, defence, dividend yield, business cycle); about 9% is debt.", ""]

    # ---------------------------------------------------------------- 4. asset classes, long run
    L += ["## 4. What each asset class has done over the long run (NSE indices)", "",
          "| Asset | From | CAGR | Volatility | Max drawdown | Longest under water (sessions) | Worst 1 year | 1y windows < 0 |",
          "|---|---|---|---|---|---|---|---|"]
    series = {}
    for label, iid in ASSETS:
        rows = q("SELECT obs_date, close FROM price_bars WHERE instrument_id = ? AND close > 0 ORDER BY 1", [iid])
        if iid.startswith("NSE:EQ:"):   # ETF: chain the corporate-action-safe daily returns
            rr = q("SELECT obs_date, ret_simple FROM returns_daily WHERE instrument_id = ? AND quality = 'validated' ORDER BY 1", [iid])
            lv, rows = 1.0, []
            for d, x in rr:
                lv *= 1 + x
                rows.append((d, lv))
        series[iid] = dict(rows)
        st = stats(rows)
        L.append(f"| {label} | {st['from']:%b %Y} | {pct(st['cagr'])} | {st['vol']:.1%} | {pct(st['mdd'])} ({st['mdd_at']:%b %Y}) | "
                 f"{st['under'] if st['under'] is not None else 'not yet'} | {pct(st['worst1y'])} | {st['neg1y']:.0%} |")
    L += ["", "Mixes of G-Sec 4-8 yr (debt) and Nifty 50 (equity), rebalanced daily:", "",
          "| Mix | From | CAGR | Volatility | Max drawdown | Worst 1 year | 1y windows < 0 |", "|---|---|---|---|---|---|---|"]
    for label, wts in MIXES:
        common = sorted(set.intersection(*(set(series[i]) for i in wts)))
        lv, rows = 1.0, [(common[0], 1.0)]
        for a, b in zip(common, common[1:]):
            lv *= 1 + sum(w * (series[i][b] / series[i][a] - 1) for i, w in wts.items())
            rows.append((b, lv))
        st = stats(rows)
        L.append(f"| {label} | {st['from']:%b %Y} | {pct(st['cagr'])} | {st['vol']:.1%} | {pct(st['mdd'])} | {pct(st['worst1y'])} | {st['neg1y']:.0%} |")
    L.append("")

    # ---------------------------------------------------------------- 5. fund categories, last six months
    L += ["## 5. Fund categories over the last six months (AMFI, Direct-Growth plans)", "",
          "Median across schemes in each category; 'spread' = 10th to 90th percentile of scheme returns. Six months is one "
          "market phase, so treat these as a picture of behaviour (smoothness, worst day), not of future returns.", "",
          "| Category | Schemes | Return (annualised) | Spread | Volatility | Worst day | Max drawdown |",
          "|---|---|---|---|---|---|---|"]
    by_cat = defaultdict(list)
    for code, (nm, cat) in meta.items():
        if code in HELD:
            continue
        lab = next((c[0] for c in CATEGORIES if any(all(k in cat for k in kws) for kws in c[1:])), None)
        if lab == "Short Duration" and ("ultra" in cat or "to short" in cat):
            continue
        v = navs[code]
        if lab is None or len(v) < 100:
            continue
        ds = sorted(v)
        vals = np.array([v[d] for d in ds])
        if not (np.isfinite(vals).all() and (vals > 0).all()):
            continue                    # missing or zero NAVs (wound-up or newly launched schemes)
        r = vals[1:] / vals[:-1] - 1
        if np.abs(r).max() > 0.2:       # NAV glitches / segregations
            continue
        yrs = (ds[-1] - ds[0]).days / 365.25
        by_cat[lab].append(((vals[-1] / vals[0]) ** (1 / yrs) - 1, np.std(r, ddof=1) * math.sqrt(250), r.min(),
                            (vals / np.maximum.accumulate(vals) - 1).min()))
    for lab, *_ in CATEGORIES:
        x = np.array(by_cat.get(lab, []))
        if not len(x):
            continue
        L.append(f"| {lab} | {len(x)} | {pct(np.median(x[:, 0]))} | {pct(np.quantile(x[:, 0], 0.1))} to {pct(np.quantile(x[:, 0], 0.9))} | "
                 f"{np.median(x[:, 1]):.1%} | {pct(np.median(x[:, 2]), 2)} | {pct(np.median(x[:, 3]), 2)} |")
    L += ["", "## 6. Notes", "",
          "* Equity rows in section 4 exclude dividends; fund NAVs in sections 3 and 5 include them.",
          "* Tax treatment differs by category and changes with budgets (debt funds bought after 1 Apr 2023 are taxed at "
          "slab rates; arbitrage and equity-oriented funds are taxed as equity). Verify current rules before comparing "
          "post-tax returns.",
          "* Past behaviour of a category is not a promise about any scheme in it."]
    out = Path(__file__).with_name("study.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
