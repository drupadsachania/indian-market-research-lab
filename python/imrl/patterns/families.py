"""Hypothesis families for Phase 4. Each function returns [(Hypothesis, Sample | None)].

Written on 2026-11-12, after the Phase 3 descriptive report (regime shares, correlations, listing
medians) had been seen, but BEFORE any conditional test here was run. That is weaker than
pre-registration before seeing any data, and it is a limitation of every result below.

Conventions:
* Forward returns start the session AFTER the condition is observed (no same-day information).
* Sums of daily log returns only over consecutive NSE sessions with no gaps.
* Regime and VIX conditions are point-in-time (use only data up to the observation date)."""
from __future__ import annotations

import math
from datetime import date

import numpy as np

from imrl.market.common import REGISTERED_STOCK_START, instrument_for_symbol, series, sessions
from imrl.patterns.engine import Hypothesis, Sample

NIFTY = "NSE_IDX:NIFTY_50"
COMMON_ALTS = ["Chance: many hypotheses are tested; BH controls the false-discovery rate within a family only.",
               "A few episodes (2020 Covid crash, 2022 rate hikes, 2026 sell-off) can dominate a decade of data."]
COMMON_LIMITS = ["Price indices (dividends excluded).", "No transaction costs; descriptive history, not a strategy.",
                 "One market and about 10 years: few independent regimes."]


# ----------------------------------------------------------------------------------------------- data helpers
def forward(rets: dict, cal: list[date], h: int) -> dict[date, tuple[float, float, date]]:
    """date t -> (sum of log returns over the next h sessions, their annualised volatility, last date)."""
    out = {}
    for i in range(len(cal) - h):
        path = cal[i + 1:i + 1 + h]
        if all(d in rets for d in path):
            xs = [rets[d] for d in path]
            out[cal[i]] = (sum(xs), float(np.std(xs, ddof=1) * math.sqrt(252)), path[-1])
    return out


def weekly(rets: dict) -> dict[date, tuple[float, int]]:
    """ISO week (Monday date) -> (sum of daily log returns, sessions)."""
    out: dict[date, list] = {}
    for d, r in rets.items():
        k = date.fromisocalendar(*d.isocalendar()[:2], 1)
        v = out.setdefault(k, [0.0, 0])
        v[0] += r
        v[1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def _regimes(con) -> dict[date, tuple[str, str, str]]:
    return {d: (g, t, v) for d, g, t, v in con.execute(
        "SELECT obs_date, regime, trend, vol FROM regime_daily WHERE regime IS NOT NULL").fetchall()}


def _closes(con, iid) -> dict[date, float]:
    return dict(con.execute("SELECT obs_date, close FROM price_bars WHERE instrument_id = ? AND close > 0", [iid]).fetchall())


def _hyp(id, family, title, definition, effect_label, alts=(), limits=(), **kw) -> Hypothesis:
    return Hypothesis(id, family, title, definition, effect_label, list(alts) + COMMON_ALTS,
                      list(limits) + COMMON_LIMITS, **kw)


# ----------------------------------------------------------------------------------------------- families
def regime_forward(con, h: int) -> list:
    """Does the point-in-time Nifty 50 regime say anything about the next month?"""
    cal, reg = sessions(con), _regimes(con)
    fwd = forward(series(con, NIFTY), cal, h)
    days = [d for d in cal if d in reg and d in fwd]
    out = []
    for g in ("up_calm", "up_volatile", "down_calm", "down_volatile"):
        hyp = _hyp(f"regime_fwd_{g}", "regime_forward", f"Nifty 50 next-{h}-session return when the regime is {g}",
                   f"y = sum of Nifty 50 daily log returns over sessions t+1..t+{h}; d = 1 if regime_daily(t) = {g} "
                   f"(regimes-v1: close vs SMA200, rv20 vs median of previous 250 rv20); OLS y = a + b d, "
                   f"Newey-West lags {h}.",
                   f"b = mean next-{h}-session log return in {g} minus in the other three regimes",
                   ["Regime labels are built from past returns, so any effect may be ordinary momentum or "
                    "mean reversion rather than something specific to the regime definition.",
                    "The four regime tests are not independent (the labels partition the sample)."],
                   ["Thresholds (SMA200, rv20 median) are conventions, not optimised; other choices may differ."])
        out.append((hyp, Sample(days, [fwd[d][2] for d in days], np.array([fwd[d][0] for d in days]),
                                np.array([1.0 if reg[d][0] == g else 0.0 for d in days]), horizon=h)))
    hyp = _hyp("regime_fwd_vol_clustering", "regime_forward",
               "Volatility clustering: next-month realised volatility after a volatile regime (positive control)",
               f"y = annualised std of Nifty 50 daily log returns over t+1..t+{h}; d = 1 if vol(t) = 'volatile'; "
               f"OLS y = a + b d, Newey-West lags {h}.",
               "b = next-month realised volatility after 'volatile' minus after 'calm' (annualised)",
               ["Volatility clustering is one of the best-documented stylized facts; this hypothesis is a check "
                "that the engine finds a known effect, not a discovery."], [])
    out.append((hyp, Sample(days, [fwd[d][2] for d in days], np.array([fwd[d][1] for d in days]),
                            np.array([1.0 if reg[d][2] == "volatile" else 0.0 for d in days]), horizon=h,
                            unit="annualised volatility")))
    return out


def vix_forward(con, h: int, lookback: int = 250, pct: float = 0.8) -> list:
    """High India VIX relative to its own past year, and the next month."""
    cal = sessions(con)
    vix = _closes(con, "NSE_IDX:INDIA_VIX")
    fwd = forward(series(con, NIFTY), cal, h)
    vd = [d for d in cal if d in vix]
    high = {}
    for i in range(lookback, len(vd)):
        past = [vix[x] for x in vd[i - lookback:i]]
        high[vd[i]] = 1.0 if vix[vd[i]] >= np.quantile(past, pct) else 0.0
    days = [d for d in cal if d in high and d in fwd]
    common = (f"d = 1 if India VIX close(t) >= {int(pct * 100)}th percentile of its previous {lookback} closes "
              f"(point-in-time); OLS y = a + b d, Newey-West lags {h}.")
    alts = ["High VIX coincides with recent falls, so the effect may be the same as conditioning on a drawdown.",
            "VIX methodology and option market depth changed over the decade."]
    return [
        (_hyp("vix_high_fwd_return", "vix_forward", f"Nifty 50 next-{h}-session return after high India VIX",
              f"y = sum of Nifty 50 log returns over t+1..t+{h}; " + common,
              f"b = mean next-{h}-session log return after high VIX minus otherwise", alts, []),
         Sample(days, [fwd[d][2] for d in days], np.array([fwd[d][0] for d in days]),
                np.array([high[d] for d in days]), horizon=h)),
        (_hyp("vix_high_fwd_vol", "vix_forward", f"Nifty 50 next-{h}-session realised volatility after high India VIX",
              f"y = annualised std of Nifty 50 log returns over t+1..t+{h}; " + common,
              "b = next-month realised volatility after high VIX minus otherwise (annualised)",
              ["Implied volatility is the market's own volatility forecast; a positive b is expected."], []),
         Sample(days, [fwd[d][2] for d in days], np.array([fwd[d][1] for d in days]),
                np.array([high[d] for d in days]), horizon=h, unit="annualised volatility")),
    ]


def _sector_ids(con, cats=("sector", "thematic")) -> list[tuple[str, str]]:
    return con.execute(f"""SELECT instrument_id, name FROM instruments WHERE category IN {tuple(cats)}
                           AND instrument_id <> 'NSE_IDX:NIFTY_IPO' ORDER BY 1""").fetchall()


def sector_volatility(con, h: int) -> list:
    """Sector rotation during high volatility: relative returns after volatile vs calm regimes."""
    cal, reg = sessions(con), _regimes(con)
    bench = series(con, NIFTY)
    out = []
    for iid, name in _sector_ids(con):
        s = series(con, iid)
        rel = {d: s[d] - bench[d] for d in s if d in bench}
        fwd = forward(rel, cal, h)
        days = [d for d in cal if d in reg and d in fwd]
        hyp = _hyp(f"secvol_{iid.split(':')[1].lower()}", "sector_volatility",
                   f"{name} vs Nifty 50, next {h} sessions, after volatile vs calm regimes",
                   f"y = sum over t+1..t+{h} of ({name} log return - Nifty 50 log return); d = 1 if vol(t) = "
                   f"'volatile' (regimes-v1); OLS y = a + b d, Newey-West lags {h}.",
                   f"b = mean next-{h}-session relative log return after 'volatile' minus after 'calm'",
                   ["Defensive sectors (FMCG, pharma, IT) have low beta, so they outperform when the market "
                    "falls; a positive b may simply be beta x the market's own forward return."],
                   ["Sector index constituents change; a sector's composition in 2017 differs from 2026.",
                    "Sector indices overlap (Bank, Private Bank, Fin Services share constituents)."])
        out.append((hyp, Sample(days, [fwd[d][2] for d in days], np.array([fwd[d][0] for d in days]),
                                np.array([1.0 if reg[d][2] == "volatile" else 0.0 for d in days]), horizon=h)))
    return out


def sector_momentum(con) -> list:
    """Do the strongest sectors over the past months keep outperforming next month?"""
    cal = sessions(con)
    bench = series(con, NIFTY)
    ids = _sector_ids(con, ("sector",))
    rel = {}
    for iid, _ in ids:
        s = series(con, iid)
        rel[iid] = {d: s[d] - bench[d] for d in s if d in bench}
    month_end = [cal[i] for i in range(len(cal) - 1) if (cal[i].year, cal[i].month) != (cal[i + 1].year, cal[i + 1].month)]
    pos = {d: i for i, d in enumerate(cal)}

    def path_sum(r, a, b):        # sessions (a, b]
        p = cal[pos[a] + 1:pos[b] + 1]
        return sum(r[d] for d in p) if p and all(d in r for d in p) else None

    out = []
    for look, skip, tag in ((3, 0, "3m"), (12, 1, "12-1m")):
        t_obs, t_known, y = [], [], []
        for k in range(look, len(month_end) - 1):
            me, nxt = month_end[k], month_end[k + 1]
            st, en = month_end[k - look], month_end[k - skip]
            score = {i: path_sum(rel[i], st, en) for i, _ in ids}
            fwd = {i: path_sum(rel[i], me, nxt) for i, _ in ids}
            ok = [i for i in score if score[i] is not None and fwd[i] is not None]
            if len(ok) < 8:
                continue
            ranked = sorted(ok, key=lambda i: -score[i])
            y.append(np.mean([fwd[i] for i in ranked[:3]]) - np.mean([fwd[i] for i in ranked[-3:]]))
            t_obs.append(me)
            t_known.append(nxt)
        hyp = _hyp(f"sector_momentum_{tag.replace('-', '_')}", "sector_momentum",
                   f"Sector momentum ({tag}): top-3 minus bottom-3 sectors, next month",
                   f"At each month-end, rank NSE sector indices (category 'sector', >= 8 with data) by the sum of "
                   f"daily log returns relative to Nifty 50 over the previous {look} months"
                   f"{' excluding the latest month' if skip else ''}; y = next calendar month mean relative log "
                   f"return of the top 3 minus the bottom 3. Test mean(y) = 0 (d = 1 for every month), Newey-West.",
                   "mean monthly spread, top-3 minus bottom-3 (log return)",
                   ["Momentum may reflect persistent earnings revisions (a fundamental story), or slow "
                    "institutional rebalancing, rather than behaviour."],
                   ["About 15 sector indices with heavy overlap: the top-3 and bottom-3 are not diversified.",
                    "Monthly observations: ~70 in-sample, ~45 out-of-sample."])
        out.append((hyp, Sample(t_obs, t_known, np.array(y), np.ones(len(y)), horizon=1, binary=False,
                                mean_only=True)))
    return out


def calendar_effects(con) -> list:
    """Day-of-week and turn-of-month effects on Nifty 50 daily returns (a multiple-testing showcase)."""
    cal = sessions(con)
    r = series(con, NIFTY)
    days = [d for d in cal if d in r and d.isoweekday() <= 5]            # special weekend sessions excluded
    y = np.array([r[d] for d in days])
    out = []
    for wd, nm in enumerate(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"], start=1):
        hyp = _hyp(f"calendar_{nm.lower()}", "calendar", f"Nifty 50 {nm} returns vs other weekdays",
                   f"y = Nifty 50 daily log return (close-to-close, consecutive sessions, weekday sessions only); "
                   f"d = 1 on {nm}s; OLS y = a + b d, Newey-West default lags.",
                   f"b = mean {nm} log return minus mean on other weekdays",
                   ["Calendar anomalies are among the most data-mined results in finance; any finding needs "
                    "out-of-sample confirmation before it means anything."],
                   ["Monday returns include the weekend; holidays shift some weekday counts."])
        out.append((hyp, Sample(days, days, y, np.array([1.0 if d.isoweekday() == wd else 0.0 for d in days]))))
    tom = set()
    for i in range(len(days) - 1):
        if (days[i].year, days[i].month) != (days[i + 1].year, days[i + 1].month):
            tom.update(days[max(0, i):i + 4])                  # last session + first 3 of the new month
    hyp = _hyp("calendar_turn_of_month", "calendar", "Nifty 50 turn-of-month returns",
               "y = Nifty 50 daily log return; d = 1 on the last session of a month and the first 3 sessions of the "
               "next (Lakonishok-Smidt definition); OLS y = a + b d, Newey-West default lags.",
               "b = mean turn-of-month daily log return minus other days",
               ["Month-start flows (salaries, SIP debits around the 1st-10th, fund inflows) offer a mechanism, "
                "but also make the effect easy to arbitrage away."],
               ["SIP debit dates are spread across the month, so the window may not match the flow."])
    out.append((hyp, Sample(days, days, y, np.array([1.0 if d in tom else 0.0 for d in days]))))
    return out


def bonds_banks(con) -> list:
    """Bond-price moves vs rate-sensitive sectors, beyond the market's own move (weekly regression)."""
    w_n, w_g = weekly(series(con, NIFTY)), weekly(series(con, "NSE_IDX:GSEC_10Y_BENCHMARK"))
    out = []
    for iid, nm in (("NSE_IDX:NIFTY_BANK", "Nifty Bank"), ("NSE_IDX:NIFTY_PSU_BANK", "Nifty PSU Bank"),
                    ("NSE_IDX:NIFTY_PRIVATE_BANK", "Nifty Private Bank"), ("NSE_IDX:NIFTY_REALTY", "Nifty Realty")):
        w_s = weekly(series(con, iid))
        wk = sorted(k for k in w_s if k in w_n and k in w_g and w_s[k][1] == w_n[k][1] == w_g[k][1] >= 3)
        hyp = _hyp(f"bonds_{iid.split(':')[1].lower()}", "bonds_banks",
                   f"{nm} weekly return vs 10-year G-Sec index, controlling for Nifty 50",
                   f"Weekly (ISO week) sums of daily log returns, weeks with >= 3 sessions common to all three; "
                   f"OLS {nm} = a + b GSEC_10Y + c NIFTY_50, Newey-West default lags.",
                   "b = sector log return per unit of 10-year G-Sec index log return, beyond market beta",
                   ["Bond prices and bank stocks may both respond to the same news (RBI policy, inflation prints) "
                    "rather than one driving the other: a co-movement, not causation.",
                    "Banks hold G-Secs: mark-to-market gains when yields fall are a direct accounting channel."],
                   ["The G-Sec index is a price index, a proxy for minus duration x yield change; actual yields "
                    "(RBI DBIE / FBIL) are not loaded.", "Coincident relationship, not predictive."])
        out.append((hyp, Sample(wk, wk, np.array([w_s[k][0] for k in wk]), np.array([w_g[k][0] for k in wk]),
                                controls=np.array([w_n[k][0] for k in wk]), binary=False)))
    return out


def gold_equity_weakness(con) -> list:
    """Gold (GOLDBEES ETF price) in weeks of equity weakness."""
    gold = instrument_for_symbol(con, "GOLDBEES")
    if not gold:
        return []
    # registered on the ETF history from Nov 2021: the 2015-2021 backfill must not change the sample
    g = {d: r for d, r in series(con, gold).items() if d > REGISTERED_STOCK_START}
    w_e, w_g = weekly(series(con, "NSE_IDX:NIFTY_500")), weekly(g)
    closes = _closes(con, "NSE_IDX:NIFTY_500")
    wk = sorted(k for k in w_g if k in w_e and w_g[k][1] >= 3 and w_e[k][1] >= 3)
    # drawdown at the START of each week (last close of the previous week vs running max): point-in-time
    cd = sorted(closes)
    peak, last, dd_before, j = 0.0, None, {}, 0
    for k in wk:
        while j < len(cd) and cd[j] < k:
            peak = max(peak, closes[cd[j]])
            last = closes[cd[j]]
            j += 1
        dd_before[k] = last / peak - 1 if peak and last else 0.0
    alts = ["Gold in rupees includes USD/INR: the rupee tends to weaken in risk-off weeks, which lifts rupee gold "
            "even if dollar gold is flat (USD/INR not loaded, so the two cannot be separated)."]
    limits = ["GOLDBEES market price (from Nov 2021), not spot gold or NAV; about 5 years.",
              "Only a handful of distinct equity-weakness episodes in the sample."]
    y = np.array([w_g[k][0] for k in wk])
    return [
        (_hyp("gold_equity_down_week", "gold_equity", "Gold ETF return in weeks when Nifty 500 falls 2% or more",
              "Weekly (ISO week) sums of daily log returns, weeks with >= 3 sessions; d = 1 if Nifty 500 weekly log "
              "return <= log(0.98); OLS gold = a + b d, Newey-West default lags. Coincident (same week).",
              "b = mean gold weekly log return in weeks Nifty 500 fell >= 2% minus other weeks", alts, limits,
              short_history=True),
         Sample(wk, wk, y, np.array([1.0 if w_e[k][0] <= math.log(0.98) else 0.0 for k in wk]), horizon=1)),
        (_hyp("gold_equity_drawdown", "gold_equity", "Gold ETF weekly return while Nifty 500 is 10%+ below its peak",
              "d = 1 if, at the start of the week, Nifty 500 close is >= 10% below its running maximum (since the "
              "start of loaded history); y = gold weekly log return; OLS y = a + b d, Newey-West default lags.",
              "b = mean gold weekly log return during 10%+ equity drawdowns minus otherwise", alts, limits,
              short_history=True),
         Sample(wk, wk, y, np.array([1.0 if dd_before[k] <= -0.10 else 0.0 for k in wk]), horizon=1)),
    ]


def listings_regime(con, h: int) -> list:
    """New NSE listings' first-month excess return by market regime at listing."""
    rows = con.execute("""SELECT l.list_date, l.segment, l.ret_1m - l.bench_1m, r.trend, r.vol
                          FROM ipo_listings l JOIN regime_daily r ON r.obs_date = l.list_date
                          WHERE l.ret_1m IS NOT NULL AND l.bench_1m IS NOT NULL AND r.regime IS NOT NULL
                          ORDER BY 1""").fetchall()
    cal = sessions(con)
    pos = {d: i for i, d in enumerate(cal)}
    out = []
    for seg in ("Main board", "SME"):
        rs = [r for r in rows if r[1] == seg and r[0] in pos and pos[r[0]] + h < len(cal)]
        t_obs = [r[0] for r in rs]
        t_known = [cal[pos[r[0]] + h] for r in rs]
        y = np.array([r[2] for r in rs])
        clusters = [f"{d.year}-{d.month:02d}" for d in t_obs]
        key = seg.lower().replace(" ", "_")
        for cond, label, fn in (("uptrend", "uptrend (Nifty 50 above its 200-session average)", lambda r: r[3] == "up"),
                                ("volatile", "volatile regime", lambda r: r[4] == "volatile")):
            hyp = _hyp(f"listings_{key}_{cond}", "listings_regime",
                       f"{seg} new listings: first-month excess return when listed in a {label}",
                       f"Listings from ipo_listings (listings-v2); y = ret_1m - Nifty 500 over the same {h} sessions "
                       f"from the day-1 close; d = 1 if regime_daily(list date) is {label}; OLS y = a + b d with "
                       f"standard errors clustered by listing month.",
                       f"b = mean first-month excess return (simple) when listed in a {label} minus otherwise",
                       ["Issuers time listings to strong markets (hot-issue cycles), so regime and issuer quality "
                        "are confounded.", "SME listings are thinly traded; prices can move on little volume."],
                       ["Not only IPOs: includes BSE-only companies and BSE SME migrations newly listing on NSE.",
                        "Survivorship: listings that stop trading in the first month are excluded.",
                        "No issue price: excludes the listing-day pop vs the offer price."],
                       short_history=True)
            out.append((hyp, Sample(t_obs, t_known, y, np.array([1.0 if fn(r) else 0.0 for r in rs]), horizon=h,
                                    clusters=clusters, unit="simple return")))
    return out


def unavailable() -> list:
    """Spec examples that cannot be tested with loaded data. Registered so the gap stays visible."""
    rows = [
        ("macro_crude_inflation_sectors", "Crude oil vs inflation-sensitive sectors (paints, OMCs, aviation, FMCG)",
         "Crude oil prices (Brent or MCX crude): no approved free daily source loaded."),
        ("macro_usdinr_exporters", "USD/INR vs export-oriented sectors (IT, pharma)",
         "USD/INR reference rate: FBIL is manual-download only; RBI site blocked for automated access."),
        ("macro_yields_banks", "Government bond YIELDS vs banking stocks",
         "Yield series from RBI DBIE / FBIL / CCIL (to investigate). Proxy tested instead: bonds_banks family "
         "(G-Sec index prices)."),
        ("flows_breadth", "Institutional (FPI/DII) flows vs market breadth",
         "Daily FPI flows (NSDL, to investigate) and NSE FII/DII provisional data (not in sources.yaml)."),
        ("macro_sector_conditions", "Sectors that outperform under particular macroeconomic conditions",
         "CPI, IIP, GDP, repo rate history (MOSPI / RBI DBIE, to investigate)."),
        ("etf_corrections_nav", "ETF behaviour during market corrections (premium/discount to NAV)",
         "AMFI NAV history (backlog). Market-price tracking only is in the Phase 3 report."),
    ]
    return [(Hypothesis(i, "unavailable", t, "Not testable yet: " + need, "-", [], [], data_status="unavailable",
                        needs=need), None) for i, t, need in rows]


def all_families(con, h: int) -> list:
    out = []
    for fn in (lambda: regime_forward(con, h), lambda: vix_forward(con, h), lambda: sector_volatility(con, h),
               lambda: sector_momentum(con), lambda: calendar_effects(con), lambda: bonds_banks(con),
               lambda: gold_equity_weakness(con), lambda: listings_regime(con, h), unavailable):
        out += fn()
    return out
