"""Markdown baseline report from the Phase 3 derived tables. Descriptive only: every statistic shows
its window and sample size; nothing here is a forecast or a recommendation."""
from __future__ import annotations

import math
from datetime import datetime

import duckdb

from imrl.config import Settings
from imrl.market import breadth, returns, snapshot, stylized


def _p(x, nd=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:+.{nd}f}%"


def _f(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.{nd}f}"


def _table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write(settings: Settings, con: duckdb.DuckDBPyConnection) -> str:
    asof = con.execute("SELECT max(obs_date) FROM price_bars WHERE source_id='nse_index_close'").fetchone()[0]
    names = dict(con.execute("SELECT instrument_id, name FROM instruments").fetchall())
    cat = dict(con.execute("SELECT instrument_id, coalesce(category, asset_class) FROM instruments").fetchall())
    nm = lambda i: names.get(i) or i  # noqa: E731
    L = [f"# IMRL baseline analytics: data as of {asof}",
         f"Generated {datetime.now(settings.tz):%Y-%m-%d %H:%M} IST. Methods: {returns.METHOD_VERSION}, "
         f"{stylized.METHOD_VERSION}, {snapshot.METHOD_VERSION}, {breadth.METHOD_VERSION}. "
         "Descriptive statistics of stored NSE data only. No forecasts, signals or recommendations.", ""]

    n_ret, n_inst, n_adj = con.execute("""SELECT count(*), count(DISTINCT instrument_id),
                                          count(*) FILTER (prev_close_adjusted) FROM returns_daily""").fetchone()
    L += ["## 1. Coverage",
          f"* {n_ret:,} daily returns across {n_inst:,} instruments (consecutive sessions only).",
          f"* {n_adj:,} security-days where NSE's published previous close differs from our stored close by "
          "more than 0.1%: **corporate-action candidates**. Their returns use the published close, so splits "
          "and bonuses don't appear as crashes.", ""]

    b = con.execute("SELECT obs_date, n, advances, declines, unchanged, ad_ratio FROM breadth_daily "
                    "ORDER BY obs_date DESC LIMIT 10").fetchall()
    b20, bmed, bn = con.execute("""SELECT (SELECT avg(ad_ratio) FROM (SELECT ad_ratio FROM breadth_daily ORDER BY obs_date DESC LIMIT 20)),
                                         median(ad_ratio), count(*) FROM breadth_daily""").fetchone()
    L += ["## 2. Market breadth: NSE main board (EQ series)",
          f"Average A/D ratio over the last 20 sessions: **{_f(b20)}**; median over all {bn:,} stored sessions: "
          f"{_f(bmed)}.", "",
          _table(["Session", "Stocks", "Advances", "Declines", "Unchanged", "A/D"],
                 [[d, f"{n:,}", a, dcl, u, _f(r)] for d, n, a, dcl, u, r in b]), ""]

    snap = con.execute("""SELECT instrument_id, close, ret_1s, ret_1m, ret_3m, ret_ytd, ret_1y, rv20, rv60, ewma_vol,
                                 dd_current, mdd_full, mdd_full_peak, mdd_full_trough, pct_vs_sma200,
                                 rel_1y_vs_nifty50, history_start, n_returns
                          FROM snapshot_indices ORDER BY instrument_id""").fetchall()
    order = {"broad": 0, "sector": 1, "thematic": 2, "gsec": 3, "overnight": 4, "volatility": 5}
    snap.sort(key=lambda r: (order.get(cat.get(r[0]), 9), r[0]))
    L += ["## 3. Index snapshot",
          "Trailing returns are calendar windows (1m = 30 days, 3m = 91, 1y = 365). Volatility is annualised from "
          "daily log returns (rv20 / rv60 = last 20 / 60 sessions; EWMA λ = 0.94). Drawdowns are on closing levels "
          "over the stored history (start date shown).", "",
          _table(["Index", "Close", "1 sess", "1m", "3m", "YTD", "1y", "rv20", "rv60", "EWMA vol", "From peak",
                  "Max DD (dates)", "vs 200d avg", "1y vs Nifty 50", "History from (n)"],
                 [[nm(i), _f(c), _p(r1), _p(m1), _p(m3), _p(yt), _p(y1), _p(v20, 0), _p(v60, 0), _p(ev, 0), _p(dc),
                   f"{_p(md)} ({pk}→{tr})", _p(s200), _p(rel), f"{hs} ({n:,})"]
                  for i, c, r1, m1, m3, yt, y1, v20, v60, ev, dc, md, pk, tr, s200, rel, hs, n in snap]), ""]

    st = con.execute("""SELECT instrument_id, "window", n, start, "end", ann_vol, skew, excess_kurtosis, jb_p, acf1_r,
                               lb10_r_p, acf1_abs, acf20_abs, lb10_sq_p, leverage_corr, monthly_excess_kurtosis, n_months
                        FROM stats_stylized WHERE status = 'ok' ORDER BY instrument_id, "window" """).fetchall()
    asset_ids = {i for (i,) in con.execute(
        f"SELECT instrument_id FROM instruments WHERE asset_class IN {stylized.ASSET_RETURN_CLASSES}").fetchall()}
    for w in ("full", "5y"):
        rows_all = [r for r in st if r[1] == w]
        rows = [r for r in rows_all if r[0] in asset_ids]     # counts: asset-return series only (not VIX)
        if not rows:
            continue
        k = len(rows)
        heavy = sum(r[7] > 0 and r[8] < 0.01 for r in rows)
        small_ac = sum(abs(r[9]) < 0.1 for r in rows)
        lb_sig = sum(r[10] < 0.05 for r in rows)
        clus = sum(r[11] > 0.1 and r[13] < 0.01 for r in rows)
        lev = sum(r[14] < 0 for r in rows)
        agg = sum(r[15] is not None and r[15] < r[7] for r in rows)
        L += [f"## 4{'a' if w == 'full' else 'b'}. Stylized facts: window `{w}` ({k} asset-return series)",
              "Counts of equity and G-Sec index series showing each property (Cont 2001). India VIX is listed "
              "below for reference but not counted: it measures volatility, not an asset's return. Thresholds are "
              "descriptive conventions, not hypothesis tests of a trading idea.", "",
              _table(["Property", "Test used here", "Series showing it"], [
                  ["Heavy tails", "excess kurtosis > 0 and Jarque-Bera p < 0.01", f"{heavy}/{k}"],
                  ["Little linear autocorrelation", "abs(ACF lag 1 of returns) < 0.1", f"{small_ac}/{k}"],
                  ["…but some is statistically detectable", "Ljung-Box Q(10) on returns, p < 0.05", f"{lb_sig}/{k}"],
                  ["Volatility clustering", "ACF lag 1 of |returns| > 0.1 and Ljung-Box on r² p < 0.01", f"{clus}/{k}"],
                  ["Leverage effect", "corr(r_t, |r_t+1|) < 0", f"{lev}/{k}"],
                  ["Aggregational Gaussianity", "monthly excess kurtosis < daily", f"{agg}/{k}"]]), "",
              _table(["Series", "n (from→to)", "Ann. vol", "Skew", "Ex. kurt", "JB p", "ACF1 r", "LB(10) p",
                      "ACF1 |r|", "ACF20 |r|", "LB(10) r² p", "Leverage", "Monthly ex. kurt (months)"],
                     [[nm(i), f"{n:,} ({s}→{e})", _p(v, 0), _f(sk), _f(ku), f"{jp:.1e}", _f(a1, 3), f"{lbp:.1e}",
                       _f(aa, 3), _f(a20, 3), f"{lsp:.1e}", _f(lv, 3), f"{_f(mk)} ({nmo})"]
                      for i, _, n, s, e, v, sk, ku, jp, a1, lbp, aa, a20, lsp, lv, mk, nmo in rows_all]), ""]
    ins = con.execute("SELECT instrument_id, \"window\", n FROM stats_stylized WHERE status='insufficient_data'").fetchall()
    L += ["## 5. Caveats",
          "* NSE indices here are **price** indices; dividends are excluded, so long-run returns are understated "
          "versus total-return indices (not yet sourced).",
          "* Stock-level returns rely on NSE's published previous close for corporate actions. A full "
          "corporate-action table (splits, bonuses, dividends) is still a Phase 2 item.",
          "* Muhurat sessions (one hour, low volume) are included as sessions. The holiday calendar isn't "
          "populated, so freshness counts weekdays only.",
          "* Statistical regularities are descriptions of the past, not causal mechanisms or predictions.",
          f"* {len(ins)} series/window combinations were skipped for insufficient data (minimum sample per window)."]
    out = settings.reports_dir / "analytics" / f"baseline_{asof}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return str(out)
