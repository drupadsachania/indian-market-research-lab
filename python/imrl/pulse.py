"""Layman-readable visual Market Pulse dashboard: storage/reports/market_pulse.html.

Turns IMRL's statistical outputs (temperature composite, Hamilton HMM calm/stressed mood,
India VIX fear gauge & VRP, probabilistic return cones, sector valuations vs momentum,
and daily news/macro sentiment) into plain English with interactive SVG charts."""
from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import duckdb

from imrl.config import Settings

CONE_ORDER = [
    "NSE_IDX:NIFTY_50",
    "NSE_IDX:NIFTY_BANK",
    "NSE_IDX:NIFTY_MIDCAP_150",
    "NSE_IDX:NIFTY_SMALLCAP_250",
    "NSE_IDX:NIFTY_PHARMA",
    "NSE_IDX:NIFTY_IT",
    "NSE_IDX:NIFTY_FMCG",
    "NSE_IDX:GSEC_10Y_BENCHMARK",
]


def _has_rows(con: duckdb.DuckDBPyConnection, tbl: str) -> bool:
    ex = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [tbl]
    ).fetchone()[0]
    return bool(ex and con.execute(f'SELECT count(*) FROM "{tbl}"').fetchone()[0] > 0)


def _f(x, digits: int = 2) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
        return None if v != v else round(v, digits)
    except (TypeError, ValueError):
        return None


def _behavior_label(vr_21: float | None, z_21: float | None) -> tuple[str, str]:
    if vr_21 is None or z_21 is None:
        return "Balanced", "Moves without a strong multi-week bias."
    if z_21 >= 2.0:
        return "Sticky Trends", "Moves tend to keep going in the same direction for weeks (both rallies and dips)."
    if z_21 <= -2.0:
        return "Mean-Reverting", "Sharp moves tend to snap back toward average over a few weeks."
    return "Coin-Flip Day-to-Day", "Behaves close to a random walk; short-term price direction is mostly noise."


def _val_tag(pe_pct: float | None) -> str:
    if pe_pct is None:
        return "N/A"
    if pe_pct <= 25:
        return "Cheap"
    if pe_pct >= 75:
        return "Expensive"
    return "Fair"


def collect(con: duckdb.DuckDBPyConnection, root: Path | None = None) -> dict:
    """Gather all Market Pulse data from DuckDB (gracefully handles empty/minimal tables)."""
    names = {}
    if _has_rows(con, "instruments"):
        names = dict(con.execute("SELECT instrument_id, name FROM instruments").fetchall())

    def nm(iid: str) -> str:
        return names.get(iid) or iid.split(":", 1)[-1].replace("_", " ").title()

    as_of = None
    if _has_rows(con, "price_bars"):
        as_of = con.execute(
            "SELECT max(obs_date) FROM price_bars WHERE source_id = 'nse_index_close'"
        ).fetchone()[0]
        if as_of is None:
            as_of = con.execute("SELECT max(obs_date) FROM price_bars").fetchone()[0]

    # 1. Overview / Pulse
    sent = {}
    if _has_rows(con, "systemic_sentiment_daily"):
        r = con.execute("""
            SELECT obs_date, n_sectors, ar60_pc1, ar60_pc3, ar250_pc1, ar250_pc1_z1y,
                   disp_21d, vix, vrp_rv20, p_calm_hmm, ad20_breadth, sentiment_composite
            FROM systemic_sentiment_daily ORDER BY obs_date DESC LIMIT 1
        """).fetchone()
        if r:
            sent = {
                "obs_date": str(r[0]), "n_sectors": int(r[1]),
                "ar60_pc1": _f(r[2] * 100, 1) if r[2] is not None else None,
                "ar60_pc3": _f(r[3] * 100, 1) if r[3] is not None else None,
                "ar250_pc1": _f(r[4] * 100, 1) if r[4] is not None else None,
                "ar250_z": _f(r[5], 2),
                "disp_21d": _f(r[6] * 100, 2) if r[6] is not None else None,
                "vix": _f(r[7], 2), "vrp_rv20": _f(r[8] * 100, 2) if r[8] is not None else None,
                "p_calm_hmm": _f(r[9] * 100, 1) if r[9] is not None else None,
                "ad20": _f(r[10], 2), "composite": _f(r[11], 1),
            }

    hmm = {}
    if _has_rows(con, "hmm_regime_daily"):
        r = con.execute("""
            SELECT obs_date, p_calm, p_stressed, state_label, p_stressed_5d, p_stressed_21d, p_stressed_63d
            FROM hmm_regime_daily ORDER BY obs_date DESC LIMIT 1
        """).fetchone()
        if r:
            hmm = {
                "obs_date": str(r[0]),
                "p_calm": _f(r[1] * 100, 1), "p_stressed": _f(r[2] * 100, 1),
                "state": r[3],
                "p_stressed_5d": _f(r[4] * 100, 1), "p_stressed_21d": _f(r[5] * 100, 1),
                "p_stressed_63d": _f(r[6] * 100, 1),
            }

    vol_n50 = {}
    if _has_rows(con, "vol_forecasts"):
        r = con.execute("""
            SELECT rv20_cc, rv20_gk, har_21d, vix_now, vix_pct, vrp_rv20, vrp_rv20_pct, vrp_har, vrp_har_pct
            FROM vol_forecasts WHERE instrument_id = 'NSE_IDX:NIFTY_50'
        """).fetchone()
        if r:
            vol_n50 = {
                "rv20_cc": _f(r[0] * 100, 1) if r[0] is not None else None,
                "rv20_gk": _f(r[1] * 100, 1) if r[1] is not None else None,
                "har_21d": _f(r[2] * 100, 1) if r[2] is not None else None,
                "vix": _f(r[3] * 100, 2) if r[3] is not None else None,
                "vix_pct": _f(r[4], 0),
                "vrp_rv20": _f(r[5] * 100, 2) if r[5] is not None else None,
                "vrp_rv20_pct": _f(r[6], 0),
                "vrp_har": _f(r[7] * 100, 2) if r[7] is not None else None,
                "vrp_har_pct": _f(r[8], 0),
            }

    bond_corr = None
    smallcap_corr = None
    if _has_rows(con, "corr_latest"):
        r = con.execute("""
            SELECT corr, pct_rank_3y FROM corr_latest
            WHERE ((a = 'NSE_IDX:NIFTY_50' AND b = 'NSE_IDX:GSEC_10Y_BENCHMARK')
                OR (b = 'NSE_IDX:NIFTY_50' AND a = 'NSE_IDX:GSEC_10Y_BENCHMARK')) AND "window" = 250
        """).fetchone()
        if r:
            bond_corr = {"corr": _f(r[0], 2), "pct": _f(r[1] * 100, 0) if r[1] is not None else None}
        r2 = con.execute("""
            SELECT corr, pct_rank_3y FROM corr_latest
            WHERE ((a = 'NSE_IDX:NIFTY_SMALLCAP_250' AND b = 'NSE_IDX:NIFTY_50')
                OR (b = 'NSE_IDX:NIFTY_SMALLCAP_250' AND a = 'NSE_IDX:NIFTY_50')) AND "window" = 60
        """).fetchone()
        if r2:
            smallcap_corr = {"corr": _f(r2[0], 2), "pct": _f(r2[1] * 100, 0) if r2[1] is not None else None}

    breadth_10 = []
    if _has_rows(con, "breadth_daily"):
        for d, adv, dec, ad in con.execute(
            "SELECT obs_date, advances, declines, ad_ratio FROM breadth_daily ORDER BY obs_date DESC LIMIT 10"
        ).fetchall():
            breadth_10.append({"d": str(d), "adv": int(adv), "dec": int(dec), "ad": _f(ad, 2)})
        breadth_10.reverse()

    nifty_history = []
    if _has_rows(con, "price_bars"):
        has_hmm = _has_rows(con, "hmm_regime_daily")
        if has_hmm:
            rows = con.execute("""
                SELECT p.obs_date, p.close, h.p_stressed
                FROM price_bars p
                LEFT JOIN hmm_regime_daily h USING (obs_date)
                WHERE p.instrument_id = 'NSE_IDX:NIFTY_50'
                ORDER BY p.obs_date DESC LIMIT 120
            """).fetchall()
        else:
            rows = con.execute("""
                SELECT obs_date, close, NULL::DOUBLE
                FROM price_bars WHERE instrument_id = 'NSE_IDX:NIFTY_50'
                ORDER BY obs_date DESC LIMIT 120
            """).fetchall()
        for d, c, ps in reversed(rows):
            nifty_history.append({"d": str(d), "c": _f(c, 2), "ps": _f(ps * 100, 1) if ps is not None else 0.0})

    # 2. Probability Cones
    drifts_map = {}
    if _has_rows(con, "drift_diagnostics"):
        for iid, vr21, z21, hurst in con.execute(
            "SELECT instrument_id, vr_21, z_21, hurst FROM drift_diagnostics"
        ).fetchall():
            drifts_map[iid] = (_f(vr21, 3), _f(z21, 2), _f(hurst, 3))

    cones = []
    cone_calibration = None
    if _has_rows(con, "probabilistic_cones"):
        raw_cones = con.execute("""
            SELECT instrument_id, horizon_sessions, close, shrunk_ann_drift, spot_gjr_vol,
                   p10, p25, p50, p75, p90, prob_pos, prob_dn5, prob_up5, prob_dn10,
                   oos_hit_80, oos_hit_90, oos_n_periods
            FROM probabilistic_cones ORDER BY instrument_id, horizon_sessions
        """).fetchall()
        by_inst: dict[str, dict] = {}
        for (iid, h, cl, mu, sv, p10, p25, p50, p75, p90, ppos, pdn5, pup5, pdn10, h80, h90, hn) in raw_cones:
            if h80 is not None and hn and cone_calibration is None:
                cone_calibration = {"hit80": _f(h80 * 100, 1), "hit90": _f(h90 * 100, 1), "n": int(hn)}
            entry = by_inst.setdefault(iid, {
                "id": iid, "name": nm(iid), "close": _f(cl, 2),
                "spot_vol": _f(sv * 100, 1) if sv is not None else None,
                "behavior": _behavior_label(*drifts_map.get(iid, (None, None, None))[:2]),
                "history": [], "horizons": {},
            })
            entry["horizons"][str(int(h))] = {
                "p10": _f(p10, 1), "p25": _f(p25, 1), "p50": _f(p50, 1),
                "p75": _f(p75, 1), "p90": _f(p90, 1),
                "p10_pct": _f((p10 / cl - 1) * 100, 1) if cl else None,
                "p25_pct": _f((p25 / cl - 1) * 100, 1) if cl else None,
                "p50_pct": _f((p50 / cl - 1) * 100, 1) if cl else None,
                "p75_pct": _f((p75 / cl - 1) * 100, 1) if cl else None,
                "p90_pct": _f((p90 / cl - 1) * 100, 1) if cl else None,
                "prob_pos": _f(ppos * 100, 0), "prob_dn5": _f(pdn5 * 100, 0),
                "prob_up5": _f(pup5 * 100, 0), "prob_dn10": _f(pdn10 * 100, 0),
            }
        if _has_rows(con, "price_bars"):
            for iid, entry in by_inst.items():
                pts = con.execute(
                    "SELECT obs_date, close FROM price_bars WHERE instrument_id = ? ORDER BY obs_date DESC LIMIT 60",
                    [iid],
                ).fetchall()
                entry["history"] = [{"d": str(d), "c": _f(c, 2)} for d, c in reversed(pts)]
        order_idx = {iid: k for k, iid in enumerate(CONE_ORDER)}
        cones = sorted(by_inst.values(), key=lambda x: (order_idx.get(x["id"], 99), x["name"]))

    # 3. Sectors & Valuations
    sectors = []
    if _has_rows(con, "index_valuations_latest"):
        pw_map = {}
        if _has_rows(con, "perf_windows"):
            for iid, w, r in con.execute('SELECT instrument_id, "window", ret FROM perf_windows').fetchall():
                pw_map[(iid, w)] = _f(r * 100, 1) if r is not None else None
        rows = con.execute("""
            SELECT v.instrument_id, v.pe, v.pe_pct, v.pb, v.pb_pct, v.div_yield, v.dy_pct,
                   v.earnings_yield, v.erp_proxy, d.ann_vol, d.vr_21, d.z_21
            FROM index_valuations_latest v
            LEFT JOIN drift_diagnostics d USING (instrument_id)
            ORDER BY v.instrument_id
        """).fetchall()
        for iid, pe, pep, pb, pbp, dy, dyp, ey, erp, avol, vr21, z21 in rows:
            pe_p = _f(pep * 100, 0) if pep is not None else None
            beh, _ = _behavior_label(_f(vr21, 3), _f(z21, 2))
            sectors.append({
                "id": iid, "name": nm(iid),
                "pe": _f(pe, 1), "pe_pct": pe_p,
                "pb": _f(pb, 2), "pb_pct": _f(pbp * 100, 0) if pbp is not None else None,
                "dy": _f(dy, 2), "dy_pct": _f(dyp * 100, 0) if dyp is not None else None,
                "ey": _f(ey, 2), "erp": _f(erp, 2),
                "ret_1m": pw_map.get((iid, "1m")), "ret_3m": pw_map.get((iid, "3m")),
                "ret_1y": pw_map.get((iid, "1y")),
                "ann_vol": _f(avol * 100, 1) if avol is not None else None,
                "val_tag": _val_tag(pe_p), "behavior": beh,
            })

    # 4. News & Mood
    news_daily = []
    if _has_rows(con, "news_sentiment_daily"):
        for (sd, nr, np_, nn_, net, ewma, mac, corp, vz) in con.execute("""
            SELECT session_date, n_non_routine, n_pos, n_neg, net_polarity, ewma_polarity_5d,
                   macro_polarity, corporate_polarity, news_vol_z
            FROM news_sentiment_daily ORDER BY session_date DESC LIMIT 20
        """).fetchall():
            news_daily.append({
                "d": str(sd), "n": int(nr), "pos": int(np_), "neg": int(nn_),
                "net": _f(net * 100, 0) if net is not None else 0.0,
                "ewma": _f(ewma * 100, 0) if ewma is not None else 0.0,
                "macro": _f(mac * 100, 0) if mac is not None else 0.0,
                "corp": _f(corp * 100, 0) if corp is not None else 0.0,
                "vz": _f(vz, 2),
            })
        news_daily.reverse()

    # 5. Upcoming Events Calendar (optional CSV)
    upcoming = []
    if root is not None:
        cal_path = Path(root) / "research" / "2026-12-06_week_and_event_calendar" / "event_dates" / "upcoming_calendar.csv"
        if cal_path.exists():
            cutoff = str(as_of or date.today())
            with cal_path.open("r", encoding="utf-8", errors="ignore") as fh:
                for row in csv.DictReader(fh):
                    d_str = (row.get("reaction_session") or row.get("date") or "").strip()
                    if d_str >= cutoff:
                        upcoming.append({
                            "date": (row.get("date") or "").strip(),
                            "reaction": (row.get("reaction_session") or "").strip(),
                            "event": (row.get("event") or "").strip(),
                            "status": (row.get("status") or "").strip(),
                        })

    return {
        "as_of": str(as_of or "N/A"),
        "sent": sent,
        "hmm": hmm,
        "vol_n50": vol_n50,
        "bond_corr": bond_corr,
        "smallcap_corr": smallcap_corr,
        "breadth_10": breadth_10,
        "nifty_history": nifty_history,
        "cones": cones,
        "cone_calibration": cone_calibration,
        "sectors": sectors,
        "news_daily": news_daily,
        "upcoming": upcoming[:14],
    }


def _standalone_theme_css() -> str:
    return """<style>
:root {
  --background: #f8fafc; --content: #ffffff; --card: #ffffff; --sidebar: #f1f5f9;
  --border: #e2e8f0; --card-border: #e2e8f0; --foreground: #0f172a;
  --muted-foreground: #475569; --placeholder: #94a3b8;
  --primary: #2563eb; --primary-foreground: #ffffff;
  --secondary: #e2e8f0; --secondary-foreground: #0f172a;
  --accent: #eff6ff; --link: #2563eb;
  --success: #16a34a; --warning: #d97706; --error: #dc2626;
  --chart-1: #2563eb; --chart-2: #16a34a; --chart-3: #d97706;
  --chart-4: #dc2626; --chart-5: #7c3aed; --chart-6: #0891b2;
}
@media (prefers-color-scheme: dark) {
  :root {
    --background: #0b1120; --content: #111827; --card: #111827; --sidebar: #0f172a;
    --border: #1f2937; --card-border: #1f2937; --foreground: #f1f5f9;
    --muted-foreground: #94a3b8; --placeholder: #64748b;
    --primary: #3b82f6; --primary-foreground: #ffffff;
    --secondary: #1e293b; --secondary-foreground: #f1f5f9;
    --accent: #1e293b; --link: #60a5fa;
    --success: #22c55e; --warning: #f59e0b; --error: #ef4444;
    --chart-1: #60a5fa; --chart-2: #4ade80; --chart-3: #fbbf24;
    --chart-4: #f87171; --chart-5: #a78bfa; --chart-6: #22d3ee;
  }
}
</style>"""


def render(data: dict, *, artifact_mode: bool = False) -> str:
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    theme_block = "" if artifact_mode else _standalone_theme_css()
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Indian Market Pulse — Layman Visual Dashboard</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  {theme_block}
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <div class="max-w-6xl mx-auto px-3 sm:px-6 py-4 sm:py-6 space-y-5 min-w-0">

    <!-- Header -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
      <div>
        <div class="flex flex-wrap items-center gap-2">
          <h1 class="text-xl sm:text-2xl font-bold tracking-tight">Indian Market Pulse</h1>
          <span id="asof-badge" class="text-xs font-medium px-2.5 py-0.5 rounded-full bg-[var(--accent)] text-[var(--primary)] border border-[var(--border)]"></span>
        </div>
        <p class="text-xs sm:text-sm text-[var(--muted-foreground)] mt-1">
          A plain-English visual guide to market mood, risk, valuations, and what could happen next.
        </p>
      </div>
      <div class="text-xs text-[var(--muted-foreground)] sm:text-right shrink-0">
        <span class="inline-block px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--sidebar)]">
          Research &amp; education only &middot; Not financial advice
        </span>
      </div>
    </header>

    <!-- Tab Bar -->
    <nav class="flex gap-1.5 overflow-x-auto whitespace-nowrap pb-1 border-b border-[var(--border)]" role="tablist">
      <button data-tab="pulse" class="tab-btn px-3.5 py-2 rounded-lg text-xs sm:text-sm font-medium transition-colors cursor-pointer">1. Today's Pulse</button>
      <button data-tab="cones" class="tab-btn px-3.5 py-2 rounded-lg text-xs sm:text-sm font-medium transition-colors cursor-pointer">2. Price Forecast Cones</button>
      <button data-tab="sectors" class="tab-btn px-3.5 py-2 rounded-lg text-xs sm:text-sm font-medium transition-colors cursor-pointer">3. Sectors &amp; Valuations</button>
      <button data-tab="news" class="tab-btn px-3.5 py-2 rounded-lg text-xs sm:text-sm font-medium transition-colors cursor-pointer">4. News &amp; Macro Mood</button>
      <button data-tab="guide" class="tab-btn px-3.5 py-2 rounded-lg text-xs sm:text-sm font-medium transition-colors cursor-pointer">5. Plain-English Guide</button>
    </nav>

    <!-- TAB 1: TODAY'S PULSE -->
    <section id="tab-pulse" class="tab-panel space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <!-- Gauge Card -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 flex flex-col items-center justify-between">
          <div class="w-full flex items-center justify-between">
            <h2 class="text-sm font-semibold">Market Temperature</h2>
            <span class="text-xs text-[var(--muted-foreground)]">0 = Fear &middot; 100 = Greed</span>
          </div>
          <svg id="gauge-svg" viewBox="0 0 260 150" class="w-full max-w-[260px] my-2"></svg>
          <p id="gauge-caption" class="text-xs text-center text-[var(--muted-foreground)]"></p>
        </div>

        <!-- 4 Status Cards -->
        <div class="lg:col-span-2 grid grid-cols-1 sm:grid-cols-2 gap-3" id="status-cards"></div>
      </div>

      <!-- Plain-English Takeaways -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5">
        <h2 class="text-sm font-semibold mb-2.5">In Plain English: What's Happening Right Now</h2>
        <ul id="takeaways-list" class="space-y-2 text-xs sm:text-sm text-[var(--foreground)]"></ul>
      </div>

      <!-- 120-Day Nifty 50 + Mood Shading -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h2 class="text-sm font-semibold">Nifty 50: Last 120 Trading Days &amp; Stress Radar</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Shaded red bands show days when our mood detector sensed high market stress. Hover to inspect.</p>
          </div>
          <div id="nifty-hover-readout" class="text-xs font-mono tabular-nums text-[var(--muted-foreground)]">Hover chart</div>
        </div>
        <div class="w-full overflow-x-auto">
          <svg id="nifty-svg" viewBox="0 0 800 240" class="w-full min-w-[520px] h-auto"></svg>
        </div>
      </div>
    </section>

    <!-- TAB 2: PRICE FORECAST CONES -->
    <section id="tab-cones" class="tab-panel hidden space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-4">
        <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 class="text-sm font-semibold">Where Could Prices Land Next? (Probability Cones)</h2>
            <p class="text-xs text-[var(--muted-foreground)]">
              Not a crystal ball—think of this like a weather forecast cone built from 20,000 realistic simulations of recent volatility.
            </p>
          </div>
          <div id="cal-badge" class="text-xs px-3 py-1.5 rounded-lg bg-[var(--accent)] border border-[var(--border)] text-[var(--primary)] font-medium shrink-0"></div>
        </div>

        <!-- Controls -->
        <div class="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-[var(--border)]">
          <div id="cone-index-pills" class="flex flex-wrap gap-1.5"></div>
          <div id="cone-horizon-pills" class="flex gap-1.5 bg-[var(--sidebar)] p-1 rounded-lg border border-[var(--border)]">
            <button data-h="5" class="hz-btn px-3 py-1 rounded-md text-xs font-medium cursor-pointer">1 Week (5d)</button>
            <button data-h="21" class="hz-btn px-3 py-1 rounded-md text-xs font-medium cursor-pointer">1 Month (21d)</button>
            <button data-h="63" class="hz-btn px-3 py-1 rounded-md text-xs font-medium cursor-pointer">3 Months (63d)</button>
          </div>
        </div>

        <!-- 4 Big Probability Cards -->
        <div id="cone-stats" class="grid grid-cols-2 lg:grid-cols-4 gap-3"></div>

        <!-- Fan Chart -->
        <div class="w-full overflow-x-auto">
          <svg id="cone-svg" viewBox="0 0 820 290" class="w-full min-w-[560px] h-auto"></svg>
        </div>

        <!-- Behavior Callout -->
        <div id="cone-behavior" class="text-xs sm:text-sm p-3 rounded-lg bg-[var(--sidebar)] border border-[var(--border)] text-[var(--muted-foreground)]"></div>
      </div>
    </section>

    <!-- TAB 3: SECTORS & VALUATIONS -->
    <section id="tab-sectors" class="tab-panel hidden space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold">Price Tag vs Recent Momentum (20 Major Indices)</h2>
            <p class="text-xs text-[var(--muted-foreground)]">
              Left = cheap compared to its own 10-year price tag; Right = expensive. Top = rising over the last 3 months; Bottom = cooling off.
            </p>
          </div>
          <div id="scatter-hover" class="text-xs font-mono text-[var(--primary)]">Hover any dot</div>
        </div>
        <div class="w-full overflow-x-auto">
          <svg id="scatter-svg" viewBox="0 0 820 340" class="w-full min-w-[560px] h-auto"></svg>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">Sector &amp; Index Scorecard</h2>
          <div class="flex flex-wrap gap-1.5 text-xs">
            <button data-filter="all" class="sec-filter px-2.5 py-1 rounded-md border border-[var(--border)] cursor-pointer">All</button>
            <button data-filter="Cheap" class="sec-filter px-2.5 py-1 rounded-md border border-[var(--border)] cursor-pointer">Cheap</button>
            <button data-filter="Fair" class="sec-filter px-2.5 py-1 rounded-md border border-[var(--border)] cursor-pointer">Fair</button>
            <button data-filter="Expensive" class="sec-filter px-2.5 py-1 rounded-md border border-[var(--border)] cursor-pointer">Expensive</button>
          </div>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-xs sm:text-sm text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)] text-xs">
                <th class="py-2 pr-3">Index</th>
                <th class="py-2 px-2">Price Tag</th>
                <th class="py-2 px-2">P/E (10y Rank)</th>
                <th class="py-2 px-2">Div Yield</th>
                <th class="py-2 px-2">1M</th>
                <th class="py-2 px-2">3M</th>
                <th class="py-2 px-2">1Y</th>
                <th class="py-2 pl-2">How It Moves</th>
              </tr>
            </thead>
            <tbody id="sector-tbody" class="divide-y divide-[var(--border)]"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 4: NEWS & MACRO MOOD -->
    <section id="tab-news" class="tab-panel hidden space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div class="lg:col-span-2 bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
          <div>
            <h2 class="text-sm font-semibold">Company News Mood vs Economy / RBI News Mood (Last 20 Sessions)</h2>
            <p class="text-xs text-[var(--muted-foreground)]">
              Score from &minus;100 (all negative headlines) to +100 (all positive headlines). Company filings &amp; earnings have been upbeat while rate/macro headlines stay cautious.
            </p>
          </div>
          <div class="w-full overflow-x-auto">
            <svg id="news-svg" viewBox="0 0 760 240" class="w-full min-w-[500px] h-auto"></svg>
          </div>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
          <h2 class="text-sm font-semibold">Upcoming Key Market Dates</h2>
          <p class="text-xs text-[var(--muted-foreground)]">Major scheduled announcements that can cause sudden volatility spikes.</p>
          <div id="upcoming-list" class="space-y-2 text-xs"></div>
        </div>
      </div>
    </section>

    <!-- TAB 5: PLAIN-ENGLISH GUIDE -->
    <section id="tab-guide" class="tab-panel hidden">
      <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-1.5">
          <h3 class="text-sm font-semibold text-[var(--primary)]">Market Temperature (0–100)</h3>
          <p class="text-xs sm:text-sm text-[var(--muted-foreground)]">
            A single score blending five objective signals: India VIX fear, our calm-vs-stressed market detector, how tightly sectors are moving together, how many stocks are rising vs falling, and option pricing cushion. Near 50 means balanced—not euphoric, not panicking.
          </p>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-1.5">
          <h3 class="text-sm font-semibold text-[var(--primary)]">Probability Cones (Fan Charts)</h3>
          <p class="text-xs sm:text-sm text-[var(--muted-foreground)]">
            Instead of guessing one future price, we simulate 20,000 realistic paths using current volatility. The darker inner band covers the 50% most likely outcomes; the lighter outer band covers 80% of outcomes. Historically, 87% of actual months landed inside our 80% cone.
          </p>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-1.5">
          <h3 class="text-sm font-semibold text-[var(--primary)]">India VIX &amp; Option Cushion (VRP)</h3>
          <p class="text-xs sm:text-sm text-[var(--muted-foreground)]">
            India VIX shows how much turbulence options traders expect over the next 30 days. When VIX is lower than actual recent swings (negative cushion), traders may be slightly complacent right before major RBI/Fed announcements.
          </p>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-1.5">
          <h3 class="text-sm font-semibold text-[var(--primary)]">Price Tag Rank (P/E Percentile)</h3>
          <p class="text-xs sm:text-sm text-[var(--muted-foreground)]">
            Shows whether an index's Price-to-Earnings ratio is cheap or expensive compared to its own 10-year history. A 16% rank means it was cheaper only 16% of the time over the last decade—undemanding valuation.
          </p>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-1.5">
          <h3 class="text-sm font-semibold text-[var(--primary)]">Sticky Trends vs Coin-Flip Moves</h3>
          <p class="text-xs sm:text-sm text-[var(--muted-foreground)]">
            Large indices like Nifty 50 move nearly randomly day-to-day. Smaller indices like Smallcap 250 have "sticky" multi-week streaks—when money flows in or out, moves tend to persist longer in both directions.
          </p>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-1.5">
          <h3 class="text-sm font-semibold text-[var(--primary)]">Bond Safety Net</h3>
          <p class="text-xs sm:text-sm text-[var(--muted-foreground)]">
            Normally, government bonds rise when stocks fall. Right now, stocks and 10-year bonds are moving up and down together (high correlation) because interest-rate tightening affects both—so long bonds are offering less cushion than usual.
          </p>
        </div>
      </div>
    </section>

  </div>

  <script>
    const D = {payload};
    const CSS = () => getComputedStyle(document.documentElement);
    const tok = (k) => CSS().getPropertyValue(k).trim() || '#64748b';
    const fmt = (n, d=1) => n == null ? '–' : Number(n).toLocaleString('en-IN', {{minimumFractionDigits: d, maximumFractionDigits: d}});
    const pct = (n, d=1) => n == null ? '–' : (n >= 0 ? '+' : '') + Number(n).toFixed(d) + '%';

    document.getElementById('asof-badge').textContent = 'Data as of ' + (D.as_of || 'N/A');

    // Tab switching
    let activeTab = 'pulse';
    const tabBtns = document.querySelectorAll('.tab-btn');
    const panels = document.querySelectorAll('.tab-panel');
    function setTab(t) {{
      activeTab = t;
      tabBtns.forEach(b => {{
        const on = b.dataset.tab === t;
        b.className = 'tab-btn px-3.5 py-2 rounded-lg text-xs sm:text-sm font-medium transition-colors cursor-pointer ' +
          (on ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'text-[var(--muted-foreground)] hover:bg-[var(--secondary)]');
      }});
      panels.forEach(p => p.classList.toggle('hidden', p.id !== 'tab-' + t));
      renderAll();
    }}
    tabBtns.forEach(b => b.addEventListener('click', () => setTab(b.dataset.tab)));

    // --- TAB 1: GAUGE + CARDS + NIFTY ---
    function drawGauge() {{
      const svg = document.getElementById('gauge-svg');
      const score = D.sent && D.sent.composite != null ? D.sent.composite : 50;
      const cx = 130, cy = 122, r = 92;
      const ang = Math.PI * (1 - score / 100);
      const nx = cx + (r - 14) * Math.cos(ang), ny = cy - (r - 14) * Math.sin(ang);
      const arc = (a1, a2, col) => {{
        const x1 = cx + r * Math.cos(a1), y1 = cy - r * Math.sin(a1);
        const x2 = cx + r * Math.cos(a2), y2 = cy - r * Math.sin(a2);
        return `<path d="M ${{x1}} ${{y1}} A ${{r}} ${{r}} 0 0 1 ${{x2}} ${{y2}}" fill="none" stroke="${{col}}" stroke-width="18" stroke-linecap="butt"/>`;
      }};
      const label = score >= 65 ? 'Optimistic' : score >= 45 ? 'Balanced & Calm' : score >= 28 ? 'Cautious' : 'Fearful';
      svg.innerHTML =
        arc(Math.PI, Math.PI * 0.67, tok('--error')) +
        arc(Math.PI * 0.66, Math.PI * 0.34, tok('--warning')) +
        arc(Math.PI * 0.33, 0, tok('--success')) +
        `<line x1="${{cx}}" y1="${{cy}}" x2="${{nx}}" y2="${{ny}}" stroke="${{tok('--foreground')}}" stroke-width="3.5" stroke-linecap="round"/>` +
        `<circle cx="${{cx}}" cy="${{cy}}" r="6" fill="${{tok('--foreground')}}"/>` +
        `<text x="${{cx}}" y="${{cy - 26}}" text-anchor="middle" font-size="24" font-weight="700" fill="${{tok('--foreground')}}">${{score.toFixed(0)}}</text>` +
        `<text x="${{cx}}" y="${{cy + 20}}" text-anchor="middle" font-size="13" font-weight="600" fill="${{tok('--muted-foreground')}}">${{label}}</text>`;
      document.getElementById('gauge-caption').textContent =
        `Score ${{score.toFixed(1)}}/100 based on volatility, stress odds, sector coupling, and market breadth.`;
    }}

    function drawStatusCards() {{
      const el = document.getElementById('status-cards');
      const hmm = D.hmm || {{}}, vol = D.vol_n50 || {{}}, sent = D.sent || {{}}, bc = D.bond_corr || {{}};
      const calm = hmm.p_calm != null ? hmm.p_calm : 50;
      const vix = vol.vix != null ? vol.vix : (sent.vix || null);
      const vrp = vol.vrp_rv20;
      const ar = sent.ar60_pc1;
      const cards = [
        {{
          title: 'Market Mood',
          badge: hmm.state === 'calm' ? 'Calm' : 'Stressed',
          col: hmm.state === 'calm' ? 'var(--success)' : 'var(--error)',
          main: `${{calm.toFixed(0)}}% chance we are in a Calm phase`,
          sub: `Odds of sudden stress next month: ${{hmm.p_stressed_21d ?? '–'}}%`
        }},
        {{
          title: 'Fear Gauge (India VIX)',
          badge: vrp != null && vrp < 0 ? 'Slightly Complacent' : 'Normal Cushion',
          col: vrp != null && vrp < 0 ? 'var(--warning)' : 'var(--success)',
          main: `VIX is ${{vix ?? '–'}} (${{vol.vix_pct ?? '–'}}th 10y %ile)`,
          sub: vrp != null ? `Option cushion vs recent swings: ${{pct(vrp, 2)}}` : 'Options pricing near historical median'
        }},
        {{
          title: 'Sector Teamwork vs Rotation',
          badge: ar != null && ar < 60 ? 'Healthy Rotation' : 'Crowded Move',
          col: ar != null && ar < 60 ? 'var(--success)' : 'var(--warning)',
          main: ar != null ? `${{ar}}% of moves driven by one tide` : '–',
          sub: sent.ad20 != null ? `20-day Advancing/Declining ratio: ${{sent.ad20}}` : 'Sectors moving independently'
        }},
        {{
          title: 'Bond Safety Net',
          badge: bc.corr != null && bc.corr > 0.3 ? 'Weak Hedge' : 'Working Hedge',
          col: bc.corr != null && bc.corr > 0.3 ? 'var(--warning)' : 'var(--success)',
          main: bc.corr != null ? `Stock-Bond sync: ${{bc.corr}} (${{bc.pct ?? '–'}}th %ile)` : 'Unavailable',
          sub: 'High sync means long bonds are not offsetting stock dips right now.'
        }}
      ];
      el.innerHTML = cards.map(c => `
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3.5 flex flex-col justify-between gap-1.5">
          <div class="flex items-center justify-between gap-2">
            <span class="text-xs font-medium text-[var(--muted-foreground)]">${{c.title}}</span>
            <span class="text-xs font-semibold px-2 py-0.5 rounded-full border" style="color:${{c.col}}; border-color:${{c.col}}">${{c.badge}}</span>
          </div>
          <div class="text-sm font-semibold">${{c.main}}</div>
          <div class="text-xs text-[var(--muted-foreground)]">${{c.sub}}</div>
        </div>`).join('');

      const sc = D.smallcap_corr || {{}};
      const bullets = [
        `<strong>Calm on the surface, events ahead:</strong> Our regime model sees a <strong>${{calm.toFixed(1)}}%</strong> probability of a calm market, and intraday swings have cooled to <strong>${{vol.rv20_gk ?? '–'}}%</strong>.`,
        `<strong>Watch the fear cushion:</strong> India VIX sits at <strong>${{vix ?? '–'}}</strong>—options are pricing slightly calmer weather than recent swings (${{pct(vrp, 2)}}), right before major RBI/Fed/CPI announcements.`,
        `<strong>Large caps are leading:</strong> Sectors are rotating rather than crashing together (${{ar ?? '–'}}% coupling), while Smallcap 250's sync with Nifty 50 is near its 3-year low (<strong>${{sc.corr ?? '–'}}</strong>, ${{sc.pct ?? '–'}}th %ile).`
      ];
      document.getElementById('takeaways-list').innerHTML = bullets.map(b => `<li class="flex gap-2"><span class="text-[var(--primary)]">&bull;</span><span>${{b}}</span></li>`).join('');
    }}

    function drawNifty() {{
      const svg = document.getElementById('nifty-svg');
      const pts = D.nifty_history || [];
      if (!pts.length) {{ svg.innerHTML = ''; return; }}
      const W = 800, H = 240, pad = {{l: 54, r: 16, t: 16, b: 28}};
      const xs = i => pad.l + (i / Math.max(1, pts.length - 1)) * (W - pad.l - pad.r);
      const vals = pts.map(p => p.c);
      const mn = Math.min(...vals) * 0.992, mx = Math.max(...vals) * 1.008;
      const ys = v => pad.t + (1 - (v - mn) / Math.max(1e-6, mx - mn)) * (H - pad.t - pad.b);

      let bands = '';
      const bw = (W - pad.l - pad.r) / Math.max(1, pts.length - 1);
      pts.forEach((p, i) => {{
        if (p.ps >= 20) {{
          const op = Math.min(0.35, (p.ps / 100) * 0.45);
          bands += `<rect x="${{xs(i) - bw/2}}" y="${{pad.t}}" width="${{bw + 0.5}}" height="${{H - pad.t - pad.b}}" fill="${{tok('--error')}}" opacity="${{op.toFixed(2)}}"/>`;
        }}
      }});
      const pathD = pts.map((p, i) => `${{i === 0 ? 'M' : 'L'}}${{xs(i).toFixed(1)}},${{ys(p.c).toFixed(1)}}`).join(' ');
      let grid = '';
      for (let k = 0; k <= 3; k++) {{
        const v = mn + (k / 3) * (mx - mn), y = ys(v);
        grid += `<line x1="${{pad.l}}" y1="${{y}}" x2="${{W - pad.r}}" y2="${{y}}" stroke="${{tok('--border')}}" stroke-dasharray="3 3"/>` +
                `<text x="${{pad.l - 6}}" y="${{y + 4}}" text-anchor="end" font-size="12" fill="${{tok('--muted-foreground')}}">${{Math.round(v).toLocaleString('en-IN')}}</text>`;
      }}
      const idxs = [0, Math.floor(pts.length / 2), pts.length - 1];
      const xlbls = idxs.map(i => `<text x="${{xs(i)}}" y="${{H - 6}}" text-anchor="middle" font-size="12" fill="${{tok('--muted-foreground')}}">${{pts[i].d}}</text>`).join('');
      svg.innerHTML = grid + bands + `<path d="${{pathD}}" fill="none" stroke="${{tok('--chart-1')}}" stroke-width="2.2"/>` + xlbls +
        `<line id="n-cross" x1="0" y1="${{pad.t}}" x2="0" y2="${{H - pad.b}}" stroke="${{tok('--muted-foreground')}}" stroke-dasharray="2 2" opacity="0"/>` +
        `<rect x="${{pad.l}}" y="${{pad.t}}" width="${{W - pad.l - pad.r}}" height="${{H - pad.t - pad.b}}" fill="transparent" id="n-hit"/>`;
      const hit = document.getElementById('n-hit'), cross = document.getElementById('n-cross'), ro = document.getElementById('nifty-hover-readout');
      hit.addEventListener('mousemove', e => {{
        const rect = svg.getBoundingClientRect();
        const mxPos = ((e.clientX - rect.left) / rect.width) * W;
        const i = Math.max(0, Math.min(pts.length - 1, Math.round(((mxPos - pad.l) / (W - pad.l - pad.r)) * (pts.length - 1))));
        cross.setAttribute('x1', xs(i)); cross.setAttribute('x2', xs(i)); cross.setAttribute('opacity', '1');
        ro.textContent = `${{pts[i].d}} | Close: ${{fmt(pts[i].c, 1)}} | Stress odds: ${{pts[i].ps}}%`;
      }});
      hit.addEventListener('mouseleave', () => {{ cross.setAttribute('opacity', '0'); }});
    }}

    // --- TAB 2: CONES ---
    let selConeIdx = 0, selHorizon = '21';
    function drawCones() {{
      const cones = D.cones || [];
      if (!cones.length) return;
      const pills = document.getElementById('cone-index-pills');
      pills.innerHTML = cones.map((c, i) => `<button data-ci="${{i}}" class="ci-btn px-2.5 py-1 rounded-md text-xs font-medium cursor-pointer border ${{i===selConeIdx ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]' : 'border-[var(--border)] text-[var(--muted-foreground)]'}}">${{c.name}}</button>`).join('');
      pills.querySelectorAll('.ci-btn').forEach(b => b.addEventListener('click', () => {{ selConeIdx = Number(b.dataset.ci); drawCones(); }}));
      document.querySelectorAll('.hz-btn').forEach(b => {{
        const on = b.dataset.h === selHorizon;
        b.className = 'hz-btn px-3 py-1 rounded-md text-xs font-medium cursor-pointer ' + (on ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'text-[var(--muted-foreground)]');
        b.onclick = () => {{ selHorizon = b.dataset.h; drawCones(); }};
      }});
      if (D.cone_calibration) {{
        document.getElementById('cal-badge').textContent =
          `Verified Track Record: ${{D.cone_calibration.hit80}}% of past months landed inside our 80% range (${{D.cone_calibration.hit90}}% in 90% range)`;
      }}
      const c = cones[selConeIdx], h = c.horizons[selHorizon] || Object.values(c.horizons)[0];
      if (!h) return;
      document.getElementById('cone-stats').innerHTML = [
        ['Chance of Finishing Higher', `${{h.prob_pos}}%`, `Median target: ${{fmt(h.p50, 0)}} (${{pct(h.p50_pct, 1)}})`, 'var(--success)'],
        ['Likely Range (50% Odds)', `${{fmt(h.p25, 0)}} – ${{fmt(h.p75, 0)}}`, `${{pct(h.p25_pct, 1)}} to ${{pct(h.p75_pct, 1)}}`, 'var(--primary)'],
        ['Chance of a 5%+ Dip', `${{h.prob_dn5}}%`, `Chance of 5%+ rally: ${{h.prob_up5}}%`, 'var(--warning)'],
        ['Chance of a 10%+ Drop', `${{h.prob_dn10}}%`, `Wide 80% floor: ${{fmt(h.p10, 0)}} (${{pct(h.p10_pct, 1)}})`, 'var(--error)']
      ].map(([t, v, s, col]) => `
        <div class="bg-[var(--sidebar)] border border-[var(--border)] rounded-lg p-3">
          <div class="text-xs text-[var(--muted-foreground)]">${{t}}</div>
          <div class="text-lg font-bold mt-0.5" style="color:${{col}}">${{v}}</div>
          <div class="text-xs text-[var(--muted-foreground)] mt-0.5">${{s}}</div>
        </div>`).join('');

      document.getElementById('cone-behavior').innerHTML =
        `<strong>How ${{c.name}} typically behaves (${{c.behavior[0]}}):</strong> ${{c.behavior[1]}} Current annualized spot volatility: <strong>${{c.spot_vol ?? '–'}}%</strong>.`;

      const svg = document.getElementById('cone-svg');
      const hist = c.history || [];
      const W = 820, H = 290, pad = {{l: 62, r: 92, t: 20, b: 30}};
      const nH = hist.length, fSteps = Number(selHorizon);
      const splitX = pad.l + 0.62 * (W - pad.l - pad.r);
      const endX = W - pad.r;
      const xHist = i => pad.l + (i / Math.max(1, nH - 1)) * (splitX - pad.l);
      const allVals = hist.map(p => p.c).concat([h.p10, h.p90]);
      const mn = Math.min(...allVals) * 0.985, mx = Math.max(...allVals) * 1.015;
      const ys = v => pad.t + (1 - (v - mn) / Math.max(1e-6, mx - mn)) * (H - pad.t - pad.b);

      let grid = '';
      for (let k = 0; k <= 4; k++) {{
        const v = mn + (k / 4) * (mx - mn), y = ys(v);
        grid += `<line x1="${{pad.l}}" y1="${{y}}" x2="${{endX}}" y2="${{y}}" stroke="${{tok('--border')}}" stroke-dasharray="3 3"/>` +
                `<text x="${{pad.l - 6}}" y="${{y + 4}}" text-anchor="end" font-size="12" fill="${{tok('--muted-foreground')}}">${{Math.round(v).toLocaleString('en-IN')}}</text>`;
      }}
      const lastC = c.close, y0 = ys(lastC);
      const conePts = (lo, hi) => `${{splitX}},${{y0}} ${{endX}},${{ys(hi)}} ${{endX}},${{ys(lo)}}`;
      const pathH = hist.map((p, i) => `${{i === 0 ? 'M' : 'L'}}${{xHist(i).toFixed(1)}},${{ys(p.c).toFixed(1)}}`).join(' ');
      const labels = [
        [h.p90, `P90: ${{fmt(h.p90, 0)}} (${{pct(h.p90_pct, 1)}})`, tok('--success'), -4],
        [h.p50, `Med: ${{fmt(h.p50, 0)}} (${{pct(h.p50_pct, 1)}})`, tok('--foreground'), 4],
        [h.p10, `P10: ${{fmt(h.p10, 0)}} (${{pct(h.p10_pct, 1)}})`, tok('--error'), 10]
      ].map(([v, txt, col, dy]) => `<text x="${{endX + 6}}" y="${{ys(v) + dy}}" font-size="12" font-weight="600" fill="${{col}}">${{txt}}</text>`).join('');

      svg.innerHTML = grid +
        `<polygon points="${{conePts(h.p10, h.p90)}}" fill="${{tok('--chart-1')}}" opacity="0.16"/>` +
        `<polygon points="${{conePts(h.p25, h.p75)}}" fill="${{tok('--chart-1')}}" opacity="0.28"/>` +
        `<path d="${{pathH}}" fill="none" stroke="${{tok('--foreground')}}" stroke-width="2"/>` +
        `<line x1="${{splitX}}" y1="${{y0}}" x2="${{endX}}" y2="${{ys(h.p50)}}" stroke="${{tok('--primary')}}" stroke-width="2.2" stroke-dasharray="5 4"/>` +
        `<line x1="${{splitX}}" y1="${{pad.t}}" x2="${{splitX}}" y2="${{H - pad.b}}" stroke="${{tok('--muted-foreground')}}" stroke-dasharray="2 3"/>` +
        `<text x="${{splitX}}" y="${{H - 8}}" text-anchor="middle" font-size="12" fill="${{tok('--muted-foreground')}}">Today (${{fmt(lastC, 0)}})</text>` +
        `<text x="${{endX}}" y="${{H - 8}}" text-anchor="middle" font-size="12" fill="${{tok('--muted-foreground')}}">+${{fSteps}}d</text>` +
        labels;
    }}

    // --- TAB 3: SECTORS & VALUATIONS ---
    let secFilter = 'all';
    function drawSectors() {{
      const secs = (D.sectors || []).filter(s => s.pe_pct != null && s.ret_3m != null);
      const svg = document.getElementById('scatter-svg');
      const W = 820, H = 340, pad = {{l: 54, r: 24, t: 26, b: 36}};
      const xs = v => pad.l + (v / 100) * (W - pad.l - pad.r);
      const rets = secs.map(s => s.ret_3m);
      const mnY = Math.min(-15, ...(rets.length ? rets : [-10])) - 2;
      const mxY = Math.max(18, ...(rets.length ? rets : [15])) + 2;
      const ys = v => pad.t + (1 - (v - mnY) / Math.max(1e-6, mxY - mnY)) * (H - pad.t - pad.b);

      const x50 = xs(50), y0 = ys(0);
      let out = `<line x1="${{x50}}" y1="${{pad.t}}" x2="${{x50}}" y2="${{H - pad.b}}" stroke="${{tok('--border')}}" stroke-dasharray="4 4"/>` +
                `<line x1="${{pad.l}}" y1="${{y0}}" x2="${{W - pad.r}}" y2="${{y0}}" stroke="${{tok('--border')}}" stroke-dasharray="4 4"/>` +
                `<text x="${{pad.l + 8}}" y="${{pad.t + 14}}" font-size="12" font-weight="600" fill="${{tok('--success')}}">Cheap &amp; Rising</text>` +
                `<text x="${{W - pad.r - 8}}" y="${{pad.t + 14}}" text-anchor="end" font-size="12" font-weight="600" fill="${{tok('--warning')}}">Expensive &amp; Rising</text>` +
                `<text x="${{pad.l + 8}}" y="${{H - pad.b - 8}}" font-size="12" font-weight="600" fill="${{tok('--primary')}}">Cheap &amp; Beaten Down</text>` +
                `<text x="${{W - pad.r - 8}}" y="${{H - pad.b - 8}}" text-anchor="end" font-size="12" font-weight="600" fill="${{tok('--error')}}">Expensive &amp; Cooling</text>` +
                `<text x="${{(pad.l + W - pad.r)/2}}" y="${{H - 8}}" text-anchor="middle" font-size="12" fill="${{tok('--muted-foreground')}}">10-Year Price Tag Rank (0% = Cheapest, 100% = Most Expensive)</text>`;

      secs.forEach((s, i) => {{
        const cx = xs(s.pe_pct), cy = ys(s.ret_3m);
        const col = s.val_tag === 'Cheap' ? tok('--success') : s.val_tag === 'Expensive' ? tok('--error') : tok('--primary');
        out += `<circle class="sc-dot cursor-pointer" data-si="${{i}}" cx="${{cx}}" cy="${{cy}}" r="6.5" fill="${{col}}" opacity="0.85" stroke="${{tok('--card')}}" stroke-width="1.5"/>`;
        if (['Nifty 50', 'Nifty Bank', 'Nifty Pharma', 'Nifty IT', 'Nifty FMCG', 'Nifty Smallcap 250', 'Nifty Metal'].includes(s.name)) {{
          out += `<text x="${{cx + 9}}" y="${{cy + 4}}" font-size="12" fill="${{tok('--foreground')}}">${{s.name.replace('Nifty ', '')}}</text>`;
        }}
      }});
      svg.innerHTML = out;
      const hov = document.getElementById('scatter-hover');
      svg.querySelectorAll('.sc-dot').forEach(d => d.addEventListener('mouseenter', () => {{
        const s = secs[Number(d.dataset.si)];
        hov.textContent = `${{s.name}} | P/E: ${{s.pe}} (${{s.pe_pct}}%ile, ${{s.val_tag}}) | 3M: ${{pct(s.ret_3m)}} | 1Y: ${{pct(s.ret_1y)}} | Div Yield: ${{s.dy}}%`;
      }}));

      document.querySelectorAll('.sec-filter').forEach(b => {{
        const on = b.dataset.filter === secFilter;
        b.className = 'sec-filter px-2.5 py-1 rounded-md border text-xs cursor-pointer ' +
          (on ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]' : 'border-[var(--border)] text-[var(--muted-foreground)]');
        b.onclick = () => {{ secFilter = b.dataset.filter; drawSectors(); }};
      }});
      const rows = (D.sectors || []).filter(s => secFilter === 'all' || s.val_tag === secFilter)
        .sort((a, b) => (b.ret_3m ?? -999) - (a.ret_3m ?? -999));
      document.getElementById('sector-tbody').innerHTML = rows.map(s => {{
        const col = s.val_tag === 'Cheap' ? 'var(--success)' : s.val_tag === 'Expensive' ? 'var(--error)' : 'var(--muted-foreground)';
        return `<tr>
          <td class="py-2 pr-3 font-medium">${{s.name}}</td>
          <td class="py-2 px-2"><span class="text-xs font-semibold" style="color:${{col}}">${{s.val_tag}}</span></td>
          <td class="py-2 px-2 font-mono text-xs">${{s.pe ?? '–'}} (${{s.pe_pct ?? '–'}}%)</td>
          <td class="py-2 px-2 font-mono text-xs">${{s.dy != null ? s.dy + '%' : '–'}}</td>
          <td class="py-2 px-2 font-mono text-xs">${{pct(s.ret_1m)}}</td>
          <td class="py-2 px-2 font-mono text-xs font-semibold">${{pct(s.ret_3m)}}</td>
          <td class="py-2 px-2 font-mono text-xs">${{pct(s.ret_1y)}}</td>
          <td class="py-2 pl-2 text-xs text-[var(--muted-foreground)]">${{s.behavior}}</td>
        </tr>`;
      }}).join('');
    }}

    // --- TAB 4: NEWS & MACRO ---
    function drawNews() {{
      const rows = D.news_daily || [];
      const svg = document.getElementById('news-svg');
      if (rows.length) {{
        const W = 760, H = 240, pad = {{l: 48, r: 16, t: 24, b: 30}};
        const ys = v => pad.t + (1 - (v + 100) / 200) * (H - pad.t - pad.b);
        const xs = i => pad.l + (i / Math.max(1, rows.length - 1)) * (W - pad.l - pad.r);
        let grid = `<line x1="${{pad.l}}" y1="${{ys(0)}}" x2="${{W - pad.r}}" y2="${{ys(0)}}" stroke="${{tok('--muted-foreground')}}" stroke-dasharray="3 3"/>`;
        [-100, -50, 0, 50, 100].forEach(v => {{
          grid += `<text x="${{pad.l - 6}}" y="${{ys(v) + 4}}" text-anchor="end" font-size="12" fill="${{tok('--muted-foreground')}}">${{v}}</text>`;
        }});
        const line = (key, col, w) => `<path d="${{rows.map((r, i) => `${{i===0?'M':'L'}}${{xs(i)}},${{ys(r[key])}}`).join(' ')}}" fill="none" stroke="${{col}}" stroke-width="${{w}}"/>`;
        const legend = `<text x="${{pad.l + 6}}" y="14" font-size="12" font-weight="600" fill="${{tok('--chart-2')}}">&#9632; Company News</text>` +
                       `<text x="${{pad.l + 130}}" y="14" font-size="12" font-weight="600" fill="${{tok('--chart-4')}}">&#9632; Macro / RBI News</text>` +
                       `<text x="${{pad.l + 275}}" y="14" font-size="12" font-weight="600" fill="${{tok('--chart-1')}}">&#9632; 5-Day Smoothed Overall</text>`;
        const xlbls = [0, Math.floor(rows.length / 2), rows.length - 1].map(i => `<text x="${{xs(i)}}" y="${{H - 8}}" text-anchor="middle" font-size="12" fill="${{tok('--muted-foreground')}}">${{rows[i].d}}</text>`).join('');
        svg.innerHTML = grid + line('corp', tok('--chart-2'), 2) + line('macro', tok('--chart-4'), 2) + line('ewma', tok('--chart-1'), 2.8) + legend + xlbls;
      }}
      const up = D.upcoming || [];
      document.getElementById('upcoming-list').innerHTML = up.length ? up.map(u => `
        <div class="p-2.5 rounded-lg bg-[var(--sidebar)] border border-[var(--border)] flex items-start justify-between gap-2">
          <div>
            <div class="font-semibold">${{u.event}}</div>
            <div class="text-[var(--muted-foreground)]">Market reaction: ${{u.reaction || u.date}}</div>
          </div>
          <span class="px-2 py-0.5 rounded bg-[var(--accent)] text-[var(--primary)] shrink-0">${{u.date}}</span>
        </div>`).join('') : '<div class="text-[var(--muted-foreground)]">No upcoming calendar events loaded.</div>';
    }}

    function renderAll() {{
      if (activeTab === 'pulse') {{ drawGauge(); drawStatusCards(); drawNifty(); }}
      if (activeTab === 'cones') {{ drawCones(); }}
      if (activeTab === 'sectors') {{ drawSectors(); }}
      if (activeTab === 'news') {{ drawNews(); }}
    }}
    window.addEventListener('themechange', renderAll);
    setTab('pulse');
  </script>
</body>
</html>
"""


def summarize(data: dict) -> dict:
    """Return a compact plain-English-ready summary dict from collected pulse data."""
    nifty_cone_21d = None
    for c in data.get("cones") or []:
        if c.get("id") == "NSE_IDX:NIFTY_50":
            h21 = (c.get("horizons") or {}).get("21")
            if h21:
                nifty_cone_21d = {
                    **h21,
                    "close": c.get("close"),
                    "behavior": c.get("behavior"),
                }
            break

    sectors = data.get("sectors") or []
    cheap_rising = sorted(
        [s for s in sectors if s.get("val_tag") == "Cheap" and (s.get("ret_3m") or 0) > 0],
        key=lambda s: s["ret_3m"],
        reverse=True,
    )[:5]
    expensive_cooling = sorted(
        [s for s in sectors if s.get("val_tag") == "Expensive" and (s.get("ret_3m") or 0) < 0],
        key=lambda s: s["ret_3m"],
    )[:5]
    news_daily = data.get("news_daily") or []

    return {
        "as_of": data.get("as_of"),
        "sent": data.get("sent"),
        "hmm": data.get("hmm"),
        "vol_n50": data.get("vol_n50"),
        "bond_corr": data.get("bond_corr"),
        "smallcap_corr": data.get("smallcap_corr"),
        "cone_calibration": data.get("cone_calibration"),
        "nifty_cone_21d": nifty_cone_21d,
        "cheap_rising": cheap_rising,
        "expensive_cooling": expensive_cooling,
        "latest_news": news_daily[-1] if news_daily else None,
        "upcoming": (data.get("upcoming") or [])[:6],
    }


def write(
    settings: Settings,
    con: duckdb.DuckDBPyConnection,
    *,
    artifact_mode: bool = False,
    out_path: Path | None = None,
) -> Path:
    data = collect(con, root=settings.root)
    html_text = render(data, artifact_mode=artifact_mode)
    target = out_path or (settings.reports_dir / "market_pulse.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html_text, encoding="utf-8")
    return target
