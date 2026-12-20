"""Markdown analytics report from the Phase 3 derived tables. Descriptive only: every statistic shows
its window and sample size; nothing here is a forecast or a recommendation."""
from __future__ import annotations

import math
import statistics
from datetime import datetime

import duckdb

from imrl.config import Settings
from imrl.market import (breadth, correlations, derivatives, etf_tracking, forecast, ipo, performance, regimes,
                         returns, snapshot, stylized, valuations, volume)


def _ok(x):
    return not (x is None or (isinstance(x, float) and math.isnan(x)))


def _p(x, nd=1):
    return f"{100 * x:+.{nd}f}%" if _ok(x) else "–"


def _f(x, nd=2):
    return f"{x:,.{nd}f}" if _ok(x) else "–"


def _table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def _median(xs):
    xs = [x for x in xs if _ok(x)]
    return statistics.median(xs) if xs else None


def write(settings: Settings, con: duckdb.DuckDBPyConnection) -> str:
    asof = con.execute("SELECT max(obs_date) FROM price_bars WHERE source_id='nse_index_close'").fetchone()[0]
    names = dict(con.execute("SELECT instrument_id, name FROM instruments").fetchall())
    cat = dict(con.execute("SELECT instrument_id, coalesce(category, asset_class) FROM instruments").fetchall())
    nm = lambda i: names.get(i) or i  # noqa: E731
    versions = ", ".join(m.METHOD_VERSION for m in (returns, performance, stylized, snapshot, breadth, correlations,
                                                    regimes, volume, etf_tracking, ipo, derivatives, valuations, forecast))
    L = [f"# IMRL market analytics: data as of {asof}",
         f"Generated {datetime.now(settings.tz):%Y-%m-%d %H:%M} IST. Methods: {versions}.",
         "Descriptive statistics of stored NSE data only. **No forecasts, signals or recommendations.** "
         "Every figure states its window; sample sizes are shown where they vary.", ""]

    # 1. regime
    cur = con.execute("SELECT obs_date, regime, trend, vol, close, sma200, rv20, rv20_median FROM regime_daily "
                      "WHERE regime IS NOT NULL ORDER BY obs_date DESC LIMIT 1").fetchone()
    sp = regimes.spells(con)
    tot = sum(s[3] for s in sp)
    by = {}
    for g, _, _, n in sp:
        by.setdefault(g, []).append(n)
    L += ["## 1. Market regime (Nifty 50, point-in-time)",
          "Trend = close vs its 200-session average. Volatility = 20-session realised volatility vs its median over "
          "the previous 250 sessions. A descriptive state label, not a forecast.", "",
          f"**Current: `{cur[1]}`** since {sp[-1][1]} ({sp[-1][3]} sessions). Close {_f(cur[4])} vs 200-day average "
          f"{_f(cur[5])}; rv20 {_p(cur[6], 0)} vs median {_p(cur[7], 0)}.", "",
          _table(["Regime", "Share of labelled sessions", "Spells", "Median spell (sessions)", "Longest"],
                 [[g, f"{100 * sum(v) / tot:.0f}%", len(v), int(statistics.median(v)), max(v)] for g, v in sorted(by.items())]),
          f"\nLabelled sessions: {tot:,} ({sp[0][1]} → {sp[-1][2]}). Recent spells: "
          + "; ".join(f"`{g}` {s}→{e} ({n})" for g, s, e, n in sp[-5:]), ""]

    # 2. asset classes
    ac = con.execute("""SELECT label, "window", ret, n_sessions FROM perf_windows WHERE instrument_id IN
        ('NSE_IDX:NIFTY_500','NSE_IDX:GSEC_COMPOSITE','NSE_IDX:RATE_1D') OR label = 'GOLDBEES'""").fetchall()
    cell = {(lb, w): (r, n) for lb, w, r, n in ac}
    acl = [("Equity: Nifty 500", "Nifty 500"), ("G-Secs: Composite index", "Nifty Composite G-sec Index"),
           ("Gold: GOLDBEES ETF price", "GOLDBEES"), ("Cash: Nifty 1D Rate index", "Nifty 1D Rate Index")]
    ws = ["1m", "3m", "ytd", "1y", "3y", "5y"]
    L += ["## 2. Asset classes",
          "Compound returns over calendar windows ending on the latest session (shown only with ≥95% of sessions present). "
          "Gold history starts Nov 2021 (bhavcopy); equity and bond indices are price indices.", "",
          _table(["Asset class"] + ws, [[a] + [_p(cell.get((lb, w), (None,))[0]) for w in ws] for a, lb in acl]), ""]

    # 3. index snapshot
    snap = con.execute("""SELECT instrument_id, close, ret_1s, ret_1m, ret_3m, ret_ytd, ret_1y, rv20, rv60, ewma_vol,
                                 dd_current, mdd_full, mdd_full_peak, mdd_full_trough, pct_vs_sma200, sma200_slope_20,
                                 efficiency_60, up_days_60, rel_1y_vs_nifty50, history_start, n_returns
                          FROM snapshot_indices""").fetchall()
    order = {"broad": 0, "equal_weight": 1, "sector": 2, "thematic": 3, "gsec": 4, "overnight": 5, "volatility": 6}
    snap.sort(key=lambda r: (order.get(cat.get(r[0]), 9), r[0]))
    L += ["## 3. Index snapshot",
          "Volatility annualised from daily log returns (rv20/rv60 = last 20/60 sessions; EWMA λ = 0.94). Trend strength: "
          "slope of the 200-session average over 20 sessions; efficiency ratio over 60 sessions (1 = straight line, "
          "about 0 = choppy); share of up days in 60. Computed on each index's latest unbroken run of data.", "",
          _table(["Index", "Close", "1 sess", "1m", "3m", "YTD", "1y", "rv20", "rv60", "EWMA", "From peak",
                  "Max DD (dates)", "vs 200d", "200d slope", "Eff. 60", "Up days 60", "1y vs Nifty 50", "History (n)"],
                 [[nm(i), _f(c), _p(r1), _p(m1), _p(m3), _p(yt), _p(y1), _p(v20, 0), _p(v60, 0), _p(ev, 0), _p(dc),
                   f"{_p(md)} ({pk}→{tr})", _p(s200), _p(sl), _f(ef), _p(ud, 0).lstrip("+"), _p(rel), f"{hs} ({n:,})"]
                  for i, c, r1, m1, m3, yt, y1, v20, v60, ev, dc, md, pk, tr, s200, sl, ef, ud, rel, hs, n in snap]), ""]

    # 4. sectors and rotation
    rot = con.execute("SELECT as_of, instrument_id, rel_3m, ret_1m, rank_3m FROM sector_rotation").fetchall()
    dates = sorted({r[0] for r in rot})
    rk = {(d, i): k for d, i, _, _, k in rot}
    rel_now = {i: r for d, i, r, _, _ in rot if d == dates[-1]}
    secs = sorted({i for _, i, _, _, _ in rot}, key=lambda i: (rk.get((dates[-1], i)) or 99))
    pw = {(i, w): r for i, w, r in con.execute('SELECT instrument_id, "window", ret FROM perf_windows').fetchall()}
    disp = [(d, statistics.pstdev([r for dd, _, _, r, _ in rot if dd == d and _ok(r)])) for d in dates]
    L += ["## 4. Sectors: performance, relative strength and rotation",
          f"Ranked by 3-month return relative to Nifty 50 on the latest session ({dates[-1]}). The rotation grid shows "
          "that rank at each month-end (1 = strongest of the sector and thematic indices).", "",
          _table(["Index", "1w", "1m", "3m", "6m", "1y", "YTD", "3m vs Nifty 50"],
                 [[nm(i)] + [_p(pw.get((i, w))) for w in ("1w", "1m", "3m", "6m", "1y", "ytd")] + [_p(rel_now.get(i))]
                  for i in secs]), "",
          _table(["Index"] + [d.strftime("%b %y") for d in dates],
                 [[nm(i)] + [str(rk.get((d, i)) or "–") for d in dates] for i in secs]), "",
          "Cross-sector dispersion (standard deviation of 1-month returns across these indices, at each month-end): "
          + ", ".join(f"{d:%b %y} {_p(v)}" for d, v in disp), ""]

    # 5. concentration
    conc = con.execute('SELECT pair, "window", cap_ret, ew_ret, spread FROM concentration').fetchall()
    cw = ["1m", "3m", "ytd", "1y", "3y", "5y"]
    cc = {(p, w): (a, b, s) for p, w, a, b, s in conc}
    L += ["## 5. Leadership concentration",
          "Cap-weighted index return relative to its equal-weighted twin. Positive = gains concentrated in the largest "
          "constituents; negative = broad participation. Nifty 50 Equal Weight has gaps in NSE's file before its "
          "continuous history, so windows without ≥95% coverage show –.", "",
          _table(["Pair"] + cw, [[p] + [_p(cc.get((p, w), (None, None, None))[2]) for w in cw]
                                 for p in dict.fromkeys(x[0] for x in conc)]), ""]

    # 6. correlations
    cl = con.execute('SELECT a, b, "window", corr, pct_rank_3y, min_3y, max_3y, extreme, n_values FROM corr_latest').fetchall()
    vs = {(a, w): (c, pr, lo, hi, ex) for a, b, w, c, pr, lo, hi, ex, _ in cl if b == "NSE_IDX:NIFTY_50"}
    cross = [r for r in cl if r[1] != "NSE_IDX:NIFTY_50"]
    ext = [r for r in cl if r[7]]
    L += ["## 6. Correlations",
          "Pearson correlation of daily log returns over the last 60 and 250 common sessions. The 3-year percentile "
          "places today's value within its own last ~750 daily values; top or bottom 5% is flagged as an unusual "
          "relationship to investigate, not an explanation.", "",
          _table(["vs Nifty 50", "250-day", "60-day", "60-day 3y range", "60-day percentile", "Flag"],
                 [[nm(a), _f(vs[(a, 250)][0]), _f(vs[(a, 60)][0]), f"{_f(vs[(a, 60)][2])} … {_f(vs[(a, 60)][3])}",
                   f"{100 * vs[(a, 60)][1]:.0f}%", vs[(a, 60)][4]]
                  for a in sorted({a for a, w in vs}, key=lambda a: -(vs.get((a, 250), (0,))[0] or 0)) if (a, 60) in vs]), "",
          "Cross-asset pairs:", "",
          _table(["Pair", "Window", "Correlation", "3y range", "Percentile", "Flag", "n"],
                 [[f"{nm(a)} / {nm(b)}", w, _f(c), f"{_f(lo)} … {_f(hi)}", f"{100 * pr:.0f}%", ex, n]
                  for a, b, w, c, pr, lo, hi, ex, n in sorted(cross, key=lambda r: (r[0], r[1], r[2]))]),
          f"\n{len(ext)} relationships are currently at a 3-year extreme.", ""]

    # 7. breadth
    b = con.execute("SELECT obs_date, n, advances, declines, unchanged, ad_ratio FROM breadth_daily "
                    "ORDER BY obs_date DESC LIMIT 10").fetchall()
    b20, bmed, bn = con.execute("""SELECT (SELECT avg(ad_ratio) FROM (SELECT ad_ratio FROM breadth_daily ORDER BY obs_date DESC LIMIT 20)),
                                         median(ad_ratio), count(*) FROM breadth_daily""").fetchone()
    L += ["## 7. Market breadth: NSE main board (EQ series)",
          f"Average A/D ratio over the last 20 sessions: **{_f(b20)}**; median over all {bn:,} stored sessions: {_f(bmed)}.", "",
          _table(["Session", "Stocks", "Advances", "Declines", "Unchanged", "A/D"],
                 [[d, f"{n:,}", a, dc, u, _f(r)] for d, n, a, dc, u, r in b]), ""]

    # 8. volume anomalies
    va = con.execute("""SELECT obs_date, symbol, z, volume_vs_typical, ret, avg_turnover_cr, n_prior FROM volume_anomalies
                        ORDER BY z DESC LIMIT 15""").fetchall()
    nva = con.execute("SELECT count(*), count(*) FILTER (z > 3) FROM volume_anomalies").fetchone()
    L += ["## 8. Volume anomalies (latest session, liquid main-board stocks)",
          f"z-score of log volume vs the stock's previous 60 sessions; universe = {nva[0]:,} stocks averaging ≥ ₹5 crore/day "
          f"traded value; {nva[1]} have z > 3. Unusual volume has many mundane causes (block deals, index "
          "rebalancing, results, expiry).", "",
          _table(["Session", "Symbol", "z", "× typical volume", "Return", "Avg value (₹ cr/day)", "Prior sessions"],
                 [[d, s, _f(z), _f(x, 1), _p(r), _f(t, 1), n] for d, s, z, x, r, t, n in va]), ""]

    # 9. ETF tracking
    et = con.execute("""SELECT symbol, benchmark, "window", etf_ret, index_ret, tracking_diff, tracking_error_250, corr_250,
                               n_common, last_etf_date FROM etf_tracking""").fetchall()
    etd = {(s, w): (er, ir, td) for s, _, w, er, ir, td, *_ in et}
    etm = {s: (bm, te, co, n, ld) for s, bm, _, _, _, _, te, co, n, ld in et}
    L += ["## 9. ETF tracking (market price vs benchmark price index)",
          "**Read with care:** the benchmarks are price indices while ETF NAVs reinvest dividends, so differences are "
          "biased upward by roughly the index dividend yield, less fees. Market price, not NAV, so premium or discount is "
          "included. Tracking error = annualised std of daily return differences over the last 250 common sessions.", "",
          _table(["ETF", "Benchmark", "1y ETF", "1y index", "1y diff", "3y diff", "Tracking error", "Correlation",
                  "Last ETF date"],
                 [[s, nm(bm), _p(etd.get((s, "1y"), (None,) * 3)[0]), _p(etd.get((s, "1y"), (None,) * 3)[1]),
                   _p(etd.get((s, "1y"), (None,) * 3)[2], 2), _p(etd.get((s, "3y"), (None,) * 3)[2], 2), _p(te, 2),
                   _f(co, 3), ld] for s, (bm, te, co, n, ld) in etm.items()]), ""]

    # 10. new listings
    li = con.execute("""SELECT year(list_date), segment, count(*), median(day1_ret), median(ret_1m - bench_1m),
                               avg(CASE WHEN ret_1m IS NOT NULL THEN (ret_1m > bench_1m)::INT END), count(ret_1m),
                               median(ret_3m - bench_3m), count(ret_3m)
                        FROM ipo_listings GROUP BY ALL ORDER BY 1, 2""").fetchall()
    recent = con.execute("""SELECT list_date, symbol, segment, day1_ret, ret_1w, ret_1m FROM ipo_listings
                            ORDER BY list_date DESC, symbol LIMIT 10""").fetchall()
    L += ["## 10. New NSE listings (IPOs plus direct listings and migrations from BSE)",
          "**Not an IPO dataset yet.** Companies newly listing on NSE after being BSE-only, and BSE SME migrations, can't "
          "be told apart from IPOs without BSE data. There's no issue price, so gains vs the offer price are unknown. "
          "Day 1 = listing-day close vs open. Excess = listing's return minus Nifty 500 over the same sessions "
          "(from the day-1 close), computed only if the security traded every session.", "",
          _table(["Year", "Segment", "Listings", "Median day-1", "Median 1m excess", "Share beating Nifty 500 (1m)",
                  "n (1m)", "Median 3m excess", "n (3m)"],
                 [[y, s, n, _p(d1), _p(m1), f"{100 * sh:.0f}%" if _ok(sh) else "–", n1, _p(m3), n3]
                  for y, s, n, d1, m1, sh, n1, m3, n3 in li]), "",
          "Latest:", "",
          _table(["Listed", "Symbol", "Segment", "Day-1", "1w", "1m"],
                 [[d, s, g, _p(a), _p(w), _p(m)] for d, s, g, a, w, m in recent]), ""]

    # 11. derivatives
    dv = con.execute("""SELECT obs_date, underlying, pcr_near, pcr_all, fut_oi, fut_oi_change, basis_near, basis_annualised,
                               days_to_expiry FROM deriv_index_daily
                        WHERE obs_date = (SELECT max(obs_date) FROM deriv_index_daily) ORDER BY underlying""").fetchall()
    hist = {u: con.execute("""SELECT min(pcr_near), median(pcr_near), max(pcr_near), count(*) FROM
                              (SELECT pcr_near FROM deriv_index_daily WHERE underlying = ? ORDER BY obs_date DESC LIMIT 250)""",
                           [u]).fetchone() for u in ("NIFTY", "BANKNIFTY")}
    q = con.execute("""SELECT count(*) FILTER (oi_change > 0 AND price_change > 0), count(*) FILTER (oi_change > 0 AND price_change < 0),
                              count(*) FILTER (oi_change < 0 AND price_change > 0), count(*) FILTER (oi_change < 0 AND price_change < 0),
                              count(*), any_value(obs_date) FROM deriv_stock_latest""").fetchone()
    top = con.execute("""SELECT underlying, oi_change, price_change FROM deriv_stock_latest WHERE oi > 0
                         ORDER BY abs(oi_change) DESC LIMIT 10""").fetchall()
    L += ["## 11. Derivatives positioning (research only)",
          "**PCR here is not full-chain:** only strikes within ±10% of spot and the 3 nearest expiries are stored. Basis = "
          "near-month future settlement / underlying − 1, annualised over the days to expiry.", "",
          _table(["Session", "Index", "PCR (nearest expiry)", "PCR (3 expiries)", "250-session PCR range (median)",
                  "Futures OI", "OI change", "Basis", "Annualised", "Days to expiry"],
                 [[d, u, _f(pn), _f(pa), f"{_f(hist[u][0])} … {_f(hist[u][2])} ({_f(hist[u][1])})", f"{oi:,}" if oi else "–",
                   f"{doi:+,}" if _ok(doi) else "–", _p(bn, 2), _p(ba, 1), dte]
                  for d, u, pn, pa, oi, doi, bn, ba, dte in dv]), "",
          f"Stock futures on {q[5]} ({q[4]} underlyings): OI up & price up {q[0]}, OI up & price down {q[1]}, "
          f"OI down & price up {q[2]}, OI down & price down {q[3]}. Largest OI changes: "
          + ", ".join(f"{u} {_p(o)} (price {_p(p)})" for u, o, p in top), ""]

    # 12. stylized facts
    st = con.execute("""SELECT instrument_id, "window", n, start, "end", ann_vol, skew, excess_kurtosis, jb_p, acf1_r,
                               lb10_r_p, acf1_abs, acf20_abs, lb10_sq_p, leverage_corr, monthly_excess_kurtosis, n_months
                        FROM stats_stylized WHERE status = 'ok' ORDER BY instrument_id, "window" """).fetchall()
    asset_ids = {i for (i,) in con.execute(
        f"SELECT instrument_id FROM instruments WHERE asset_class IN {stylized.ASSET_RETURN_CLASSES}").fetchall()}
    for w in ("full", "5y"):
        rows_all = [r for r in st if r[1] == w]
        rows = [r for r in rows_all if r[0] in asset_ids]
        if not rows:
            continue
        k = len(rows)
        L += [f"## 12{'a' if w == 'full' else 'b'}. Stylized facts: window `{w}` ({k} asset-return series)",
              "Counts of equity and G-Sec index series showing each property (Cont 2001). India VIX is listed for "
              "reference but not counted (it measures volatility, not an asset's return).", "",
              _table(["Property", "Test used here", "Series showing it"], [
                  ["Heavy tails", "excess kurtosis > 0 and Jarque-Bera p < 0.01", f"{sum(r[7] > 0 and r[8] < 0.01 for r in rows)}/{k}"],
                  ["Little linear autocorrelation", "abs(ACF lag 1 of returns) < 0.1", f"{sum(abs(r[9]) < 0.1 for r in rows)}/{k}"],
                  ["…but some is statistically detectable", "Ljung-Box Q(10) on returns, p < 0.05", f"{sum(r[10] < 0.05 for r in rows)}/{k}"],
                  ["Volatility clustering", "ACF lag 1 of |returns| > 0.1 and Ljung-Box on r² p < 0.01",
                   f"{sum(r[11] > 0.1 and r[13] < 0.01 for r in rows)}/{k}"],
                  ["Leverage effect", "corr(r_t, |r_t+1|) < 0", f"{sum(r[14] < 0 for r in rows)}/{k}"],
                  ["Aggregational Gaussianity", "monthly excess kurtosis < daily",
                   f"{sum(r[15] is not None and r[15] < r[7] for r in rows)}/{k}"]]), "",
              _table(["Series", "n (from→to)", "Ann. vol", "Skew", "Ex. kurt", "JB p", "ACF1 r", "LB(10) p",
                      "ACF1 |r|", "ACF20 |r|", "LB(10) r² p", "Leverage", "Monthly ex. kurt (months)"],
                     [[nm(i), f"{n:,} ({s}→{e})", _p(v, 0), _f(sk), _f(ku), f"{jp:.1e}", _f(a1, 3), f"{lbp:.1e}",
                       _f(aa, 3), _f(a20, 3), f"{lsp:.1e}", _f(lv, 3), f"{_f(mk)} ({nmo})"]
                      for i, _, n, s, e, v, sk, ku, jp, a1, lbp, aa, a20, lsp, lv, mk, nmo in rows_all]), ""]

    def _has_rows(tbl: str) -> bool:
        ex = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [tbl]).fetchone()[0]
        return bool(ex and con.execute(f'SELECT count(*) FROM "{tbl}"').fetchone()[0] > 0)

    # 13. Index valuations & market drift diagnostics
    if _has_rows("index_valuations_latest") and _has_rows("drift_diagnostics"):
        vd = con.execute("""
            SELECT v.instrument_id, v.pe, v.pe_pct, v.pb, v.pb_pct, v.div_yield, v.dy_pct, v.earnings_yield,
                   v.erp_proxy, d.ann_drift, d.drift_se, d.years_95pct_sig, d.vr_5, d.z_5, d.vr_21, d.z_21, d.hurst
            FROM index_valuations_latest v
            LEFT JOIN drift_diagnostics d USING (instrument_id)
            ORDER BY d.sharpe DESC NULLS LAST, v.instrument_id""").fetchall()
        if vd:
            L += ["## 13. Index valuations & market drift diagnostics",
                  "Valuations from NSE index closes (`observations`); drift SNR and Lo-MacKinlay heteroskedasticity-robust "
                  "variance ratios (`VR(q)`, `z*(q)`) from full-history daily log returns.", "",
                  _table(["Index", "P/E (%ile)", "P/B (%ile)", "Div Yield (%ile)", "EY", "ERP vs 1D",
                          "Ann. Drift ± SE", "T* (95% yrs)", "VR(5) (z*)", "VR(21) (z*)", "Hurst"],
                         [[nm(i),
                           f"{_f(pe, 1)} ({_f(pep * 100, 0)}%)" if _ok(pe) else "–",
                           f"{_f(pb, 2)} ({_f(pbp * 100, 0)}%)" if _ok(pb) else "–",
                           f"{_f(dy, 2)}% ({_f(dyp * 100, 0)}%)" if _ok(dy) else "–",
                           f"{_f(ey, 2)}%" if _ok(ey) else "–",
                           f"{erp:+.2f}%" if _ok(erp) else "–",
                           f"{_p(mu)} ± {_p(se)}" if _ok(mu) else "–",
                           f"{_f(tstar, 1)}" if (_ok(tstar) and tstar < 500) else "–",
                           f"{_f(vr5, 3)} ({z5:+.2f})" if _ok(vr5) else "–",
                           f"{_f(vr21, 3)} ({z21:+.2f})" if _ok(vr21) else "–",
                           f"{_f(h, 3)}" if _ok(h) else "–"]
                          for i, pe, pep, pb, pbp, dy, dyp, ey, erp, mu, se, tstar, vr5, z5, vr21, z21, h in vd[:20]]), ""]

    # 14. Volatility forecasts, VRP, HMM regimes & systemic sentiment
    if _has_rows("vol_forecasts"):
        vf = con.execute("""
            SELECT instrument_id, rv20_cc, rv20_gk, har_21d, gjr_5d, gjr_21d, gjr_63d, gjr_gamma,
                   har_oos_r2, har_oos_qlike, vix_now, vrp_rv20, vrp_rv20_pct, vrp_har, vrp_har_pct
            FROM vol_forecasts ORDER BY instrument_id""").fetchall()
        L += ["## 14. Volatility forecasts, VRP, HMM regimes & systemic sentiment",
              "Garman-Klass OHLC realized vol, HAR-RV (Corsi 2009), and GJR-GARCH(1,1) term structure. "
              "OOS R² and QLIKE are evaluated strictly out-of-sample (post-2022).", "",
              _table(["Index", "CC RV20", "GK RV20", "HAR 21d", "GJR 5d", "GJR 21d", "GJR 63d", "Lev. γ",
                      "HAR OOS R²", "HAR QLIKE"],
                     [[nm(i), _p(cc, 1), _p(gk, 1), _p(h21, 1), _p(g5, 1), _p(g21, 1), _p(g63, 1),
                       _f(gam, 3), _f(hr2, 3), _f(hq, 3)]
                      for i, cc, gk, h21, g5, g21, g63, gam, hr2, hq, *_ in vf]), ""]
        n50_vrp = [r for r in vf if r[0] == "NSE_IDX:NIFTY_50" and _ok(r[10])]
        if n50_vrp:
            _, _, _, _, _, _, _, _, _, _, vix, vrp_cc, vrp_cc_p, vrp_h, vrp_h_p = n50_vrp[0]
            L.append(f"**Variance Risk Premium (Nifty 50):** India VIX `{_f(vix * 100, 2)}` | "
                     f"`VIX − RV20_CC` = `{_p(vrp_cc, 2)}` ({_f(vrp_cc_p, 0)}th %ile) | "
                     f"`VIX − HAR21d` = `{_p(vrp_h, 2)}` ({_f(vrp_h_p, 0)}th %ile).")
        if _has_rows("hmm_regime_daily"):
            hm = con.execute("""SELECT obs_date, p_calm, p_stressed, state_label, p_stressed_5d, p_stressed_21d, p_stressed_63d
                                FROM hmm_regime_daily ORDER BY obs_date DESC LIMIT 1""").fetchone()
            L.append(f"**Hamilton 2-State HMM (Nifty 50, {hm[0]}):** state `{hm[3]}` "
                     f"(P(Calm)=`{hm[1]:.1%}`, P(Stressed)=`{hm[2]:.1%}`); "
                     f"forecast P(Stressed): +5d `{hm[4]:.1%}`, +21d `{hm[5]:.1%}`, +63d `{hm[6]:.1%}`.")
        if _has_rows("systemic_sentiment_daily"):
            ss = con.execute("""SELECT obs_date, n_sectors, ar60_pc1, ar60_pc3, ar250_pc1, ar250_pc1_z1y, sentiment_composite
                                FROM systemic_sentiment_daily ORDER BY obs_date DESC LIMIT 1""").fetchone()
            L.append(f"**Systemic Coupling & Composite ({ss[0]}, {ss[1]} sectors):** "
                     f"Absorption Ratio 60d Top-1=`{ss[2]:.1%}` (Top-3=`{ss[3]:.1%}`), "
                     f"250d Top-1=`{ss[4]:.1%}` (1y z=`{ss[5]:+.2f}`), "
                     f"Sentiment Composite=`{_f(ss[6], 1)}/100`.")
        L.append("")

    # 15. Calibrated probabilistic return cones
    if _has_rows("probabilistic_cones"):
        pc = con.execute("""
            SELECT instrument_id, horizon_sessions, close, shrunk_ann_drift, spot_gjr_vol,
                   p10, p25, p50, p75, p90, prob_pos, prob_dn5, prob_dn10, oos_hit_80, oos_hit_90, oos_n_periods
            FROM probabilistic_cones ORDER BY instrument_id, horizon_sessions""").fetchall()
        cal = [r for r in pc if _ok(r[13]) and r[15]]
        cal_txt = (f" OOS Nifty 50 21d walk-forward calibration (n={cal[0][15]}): "
                   f"80% cone hit `{cal[0][13]:.1%}`, 90% cone hit `{cal[0][14]:.1%}`." if cal else "")
        L += ["## 15. Calibrated probabilistic return cones (GJR-GARCH FHS + shrunk drift)",
              "20,000-path Filtered Historical Simulation cones using GJR-GARCH(1,1) volatility, empirical "
              "standardized shocks, and Bayes-Stein shrunk drift. Descriptive probability distributions, not advice." + cal_txt, "",
              _table(["Index", "Horizon", "Close", "Shrunk Drift", "Spot Vol", "P10", "P25", "Median", "P75", "P90",
                      "P(>0)", "P(<-5%)", "P(<-10%)"],
                     [[nm(i), f"+{h}d", _f(cl, 1), _p(mu, 1), _p(sv, 1), _f(p10, 1), _f(p25, 1), _f(p50, 1), _f(p75, 1), _f(p90, 1),
                       f"{pp:.0%}", f"{pd5:.0%}", f"{pd10:.0%}"]
                      for i, h, cl, mu, sv, p10, p25, p50, p75, p90, pp, pd5, pd10, *_ in pc]), ""]

    n_ret, n_inst, n_adj = con.execute("""SELECT count(*), count(DISTINCT instrument_id),
                                          count(*) FILTER (prev_close_adjusted) FROM returns_daily""").fetchone()
    L += ["## 16. Coverage and caveats",
          f"* {n_ret:,} daily returns across {n_inst:,} instruments (consecutive sessions only); {n_adj:,} security-days "
          "where NSE's published previous close differs from our stored close by >0.1% (corporate-action candidates; their "
          "returns use the published close).",
          "* Index P/E, P/B, and Dividend Yield are ingested into `observations`; equity and bond indices remain **price** indices (total-return indices not yet sourced).",
          "* Bond **yields** aren't available (RBI/FBIL block scripts); G-Sec index levels are the proxy.",
          "* Mutual-fund NAVs (AMFI) aren't loaded yet, so there's no NAV-based ETF analysis.",
          "* Muhurat sessions count as sessions. The holiday calendar isn't populated (freshness counts weekdays only).",
          "* Statistical regularities describe the past; they aren't causal mechanisms or predictions."]
    out = settings.reports_dir / "analytics" / f"analytics_{asof}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return str(out)
