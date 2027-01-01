"""Research console: the Indicators and Research tabs of the static dashboard.

All statistics are computed HERE (Python, from stored tables) and embedded as JSON; the page's
JavaScript only filters, rebases and draws, plus close/close ratios for the period tool. Each piece
is optional: if its table does not exist yet (e.g. before `imrl analytics`), that panel says so.

Indicator definitions (shown in the page captions):
* SMA50/SMA200: mean of the last 50/200 closes, only when all of them are present.
* Drawdown: close / running maximum of all earlier closes - 1.
* rv20/rv60: annualised std (x sqrt 252) of the last 20/60 log returns between consecutive sessions,
  only when all are present. EWMA: lambda 0.94, restarted after any gap.
* Rolling correlation vs Nifty 50: corr_rolling (Phase 3, 60 and 250 common sessions)."""
from __future__ import annotations

import json
import math

import duckdb
import numpy as np

EWMA_LAMBDA = 0.94


def _has(con, t: str) -> bool:
    return bool(con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [t]).fetchone()[0])


def _r(x, nd):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)


def indicators(closes: list) -> dict:
    """closes aligned to the session calendar (None = no bar). Returns aligned indicator arrays."""
    n = len(closes)
    c = np.array([np.nan if v is None else v for v in closes], dtype=float)
    ret = np.full(n, np.nan)
    ok = ~np.isnan(c[1:]) & ~np.isnan(c[:-1]) & (c[:-1] > 0)
    ret[1:][ok] = np.log(c[1:][ok] / c[:-1][ok])

    def sma(w):
        out = [None] * n
        for i in range(w - 1, n):
            win = c[i - w + 1:i + 1]
            if not np.isnan(win).any():
                out[i] = _r(win.mean(), 2)
        return out

    def rv(w):
        out = [None] * n
        for i in range(w, n):
            win = ret[i - w + 1:i + 1]
            if not np.isnan(win).any():
                out[i] = _r(win.std(ddof=1) * math.sqrt(252), 4)
        return out

    dd, peak = [None] * n, None
    for i in range(n):
        if not np.isnan(c[i]):
            peak = c[i] if peak is None else max(peak, c[i])
            dd[i] = _r(c[i] / peak - 1, 4)
    ew, var, run = [None] * n, None, []
    for i in range(n):
        r = ret[i]
        if np.isnan(r):
            var, run = None, []
            continue
        if var is None:
            run.append(r * r)
            if len(run) == 20:                       # seed with the first 20 squared returns
                var = sum(run) / 20
            continue
        var = EWMA_LAMBDA * var + (1 - EWMA_LAMBDA) * r * r
        ew[i] = _r(math.sqrt(var * 252), 4)
    return {"sma50": sma(50), "sma200": sma(200), "dd": dd, "rv20": rv(20), "rv60": rv(60), "ewma": ew}


def collect(con: duckdb.DuckDBPyConnection, dates: list[str], series: dict) -> dict:
    pos = {d: i for i, d in enumerate(dates)}
    R: dict = {"ind": {iid: indicators(s["closes"]) for iid, s in series.items()}, "notes": []}

    def aligned(rows, nd):
        out = [None] * len(dates)
        for d, v in rows:
            k = pos.get(d.isoformat())
            if k is not None:
                out[k] = _r(v, nd)
        return out

    if _has(con, "corr_rolling"):
        R["corr"] = {}
        for a, b in con.execute("SELECT DISTINCT a, b FROM corr_rolling").fetchall():
            key = a if b == "NSE_IDX:NIFTY_50" else (b if a == "NSE_IDX:NIFTY_50" else f"{a}|{b}")
            R["corr"][key] = {str(w): aligned(con.execute(
                """SELECT obs_date, corr FROM corr_rolling WHERE a = ? AND b = ? AND "window" = ? ORDER BY 1""",
                [a, b, w]).fetchall(), 3) for w in (60, 250)}
    if _has(con, "regime_daily"):
        rows = con.execute("SELECT obs_date, regime, rv20, rv20_median FROM regime_daily ORDER BY 1").fetchall()
        reg = [None] * len(dates)
        for d, g, *_ in rows:
            if d.isoformat() in pos:
                reg[pos[d.isoformat()]] = g
        R["regime"] = {"label": reg, "rv20": aligned([(d, v) for d, _, v, _ in rows], 4),
                       "median": aligned([(d, m) for d, _, _, m in rows], 4)}
    if _has(con, "breadth_daily"):
        rows = con.execute("""SELECT obs_date, arg_max(advances, source_id = 'nse_cm_bhavcopy'),
                                     arg_max(declines, source_id = 'nse_cm_bhavcopy') FROM breadth_daily
                              GROUP BY 1 ORDER BY 1""").fetchall()
        R["breadth"] = {"dates": [d.isoformat() for d, *_ in rows], "adv": [a for _, a, _ in rows],
                        "dec": [b for _, _, b in rows]}
    if _has(con, "deriv_index_daily"):
        R["deriv"] = {}
        for (u,) in con.execute("SELECT DISTINCT underlying FROM deriv_index_daily ORDER BY 1").fetchall():
            rows = con.execute("""SELECT obs_date, pcr_near, pcr_all, basis_annualised, fut_oi FROM deriv_index_daily
                                  WHERE underlying = ? ORDER BY 1""", [u]).fetchall()
            R["deriv"][u] = {"dates": [r[0].isoformat() for r in rows], "pcr_near": [_r(r[1], 3) for r in rows],
                             "pcr_all": [_r(r[2], 3) for r in rows], "basis_ann": [_r(r[3], 4) for r in rows],
                             "fut_oi": [r[4] for r in rows]}
    if _has(con, "roughness_forecasts") and con.execute("SELECT count(*) FROM roughness_forecasts").fetchone()[0]:
        top_hdr = con.execute("""
            SELECT session_date, layer, made_at_utc, model_version
            FROM roughness_forecasts
            WHERE made_at_utc < session_date + INTERVAL '3 hours 45 minutes'   -- before 09:15 IST
            ORDER BY session_date DESC,
                     CASE layer WHEN 'R2' THEN 0 WHEN 'R1' THEN 1 WHEN 'R0' THEN 2 ELSE 3 END,
                     made_at_utc DESC
            LIMIT 1""").fetchone()
        if top_hdr:
            r_sess, r_layer, r_made, r_ver = top_hdr
            rf_rows = con.execute("""
                WITH sym AS (
                    SELECT instrument_id, arg_max(symbol, obs_date) AS symbol
                    FROM cm_bar_extras GROUP BY 1
                )
                SELECT COALESCE(s.symbol, r.instrument_id), r.range_median, r.times_normal,
                       r.range_p10, r.range_p90, r.p_double, r.drivers, r.calendar_state
                FROM roughness_forecasts r
                LEFT JOIN sym s ON s.instrument_id = r.instrument_id
                WHERE r.session_date = ? AND r.layer = ? AND r.made_at_utc = ?
                ORDER BY r.p_double DESC NULLS LAST, r.times_normal DESC
                LIMIT 20""", [r_sess, r_layer, r_made]).fetchall()
            R["roughness"] = {
                "session_date": str(r_sess),
                "layer": r_layer,
                "made_at_utc": str(r_made),
                "model_version": r_ver,
                "rows": [
                    [sym, _r(rmed, 4), _r(tnorm, 2), _r(rp10, 4), _r(rp90, 4), _r(pdbl, 3), drv or "", cstate or ""]
                    for sym, rmed, tnorm, rp10, rp90, pdbl, drv, cstate in rf_rows
                ],
            }
    if _has(con, "pattern_runs") and con.execute("SELECT count(*) FROM pattern_runs").fetchone()[0]:
        run, as_of, split, ssplit = con.execute("""SELECT run_id, data_as_of, split_date, short_split_date FROM pattern_runs
                                                   ORDER BY run_at_utc DESC LIMIT 1""").fetchone()
        hyps = []
        for hid, fam, title, defin, eff, alts, lims, status, expl in con.execute("""
                SELECT h.hypothesis_id, h.family, h.title, h.definition, h.effect_label, h.alternatives, h.limitations,
                       v.status, v.explanation FROM pattern_verdicts v JOIN pattern_hypotheses h USING (hypothesis_id)
                WHERE v.run_id = ? ORDER BY h.family, h.hypothesis_id""", [run]).fetchall():
            samples, years = {}, []
            for smp, st, en, n, nc, ne, e, lo, hi, p, q in con.execute("""
                    SELECT sample, start_date, end_date, n, n_condition, n_effective, effect, ci_low, ci_high, p_value, q_value
                    FROM pattern_results WHERE run_id = ? AND hypothesis_id = ? ORDER BY sample""", [run, hid]).fetchall():
                rec = {"start": str(st) if st else None, "end": str(en) if en else None, "n": n, "n_cond": nc,
                       "n_eff": _r(ne, 1), "effect": _r(e, 6), "lo": _r(lo, 6), "hi": _r(hi, 6), "p": _r(p, 4), "q": _r(q, 4)}
                if smp.startswith("year:"):
                    years.append([smp[5:], rec["effect"]])
                else:
                    samples[smp] = rec
            unit = "coef" if fam == "bonds_banks" else ("pp" if hid in ("regime_fwd_vol_clustering", "vix_high_fwd_vol") else "pct")
            hyps.append({"id": hid, "family": fam, "title": title, "definition": defin, "effect_label": eff,
                         "alternatives": alts, "limitations": lims, "status": status, "explanation": expl,
                         "samples": samples, "years": years, "unit": unit})
        R["patterns"] = {"run": run, "as_of": str(as_of), "split": str(split), "short_split": str(ssplit), "hyps": hyps}
    if _has(con, "sector_rotation"):
        rows = con.execute("SELECT as_of, name, rel_3m, rank_3m FROM sector_rotation ORDER BY as_of, name").fetchall()
        asof = sorted({r[0] for r in rows})
        names = sorted({r[1] for r in rows})
        rel = {(a, n): (v, k) for a, n, v, k in rows}
        R["rotation"] = {"as_of": [str(a) for a in asof], "names": names,
                         "rel": [[_r(rel.get((a, n), (None, None))[0], 4) for a in asof] for n in names],
                         "rank": [[rel.get((a, n), (None, None))[1] for a in asof] for n in names]}
    if _has(con, "graph_edges") and con.execute("SELECT count(*) FROM graph_edges").fetchone()[0]:
        snap = con.execute("SELECT max(snapshot_date) FROM graph_edges").fetchone()[0]
        nm = dict(con.execute("SELECT instrument_id, name FROM instruments").fetchall())
        rows = con.execute("""SELECT src, dst, weight, attrs FROM graph_edges WHERE snapshot_date = ? AND relation = 'correlation'
                              AND src IN (SELECT instrument_id FROM instruments WHERE category IN ('sector','thematic'))
                              AND dst IN (SELECT instrument_id FROM instruments WHERE category IN ('sector','thematic'))""",
                           [snap]).fetchall()
        secs = sorted({x for r in rows for x in r[:2]}, key=lambda i: nm.get(i, i))
        idx = {s: k for k, s in enumerate(secs)}
        m250 = [[1.0 if i == j else None for j in range(len(secs))] for i in range(len(secs))]
        m60 = [[1.0 if i == j else None for j in range(len(secs))] for i in range(len(secs))]
        for a, b, w, attrs in rows:
            i, j = idx[a], idx[b]
            m250[i][j] = m250[j][i] = _r(w, 3)
            c60 = json.loads(attrs or "{}").get("corr_60")
            m60[i][j] = m60[j][i] = _r(c60, 3)
        R["corrmat"] = {"snapshot": str(snap), "names": [nm.get(s, s) for s in secs], "250": m250, "60": m60}
        R["findings"] = [{"kind": k, "subject": s, "detail": d} for k, s, d in con.execute(
            "SELECT kind, subject, detail FROM graph_findings WHERE snapshot_date = ? ORDER BY kind, abs(metric) DESC",
            [snap]).fetchall()] if _has(con, "graph_findings") else []
        R["edge_counts"] = [[b, r, n] for b, r, n in con.execute(
            "SELECT basis, relation, count(*) FROM graph_edges WHERE snapshot_date = ? GROUP BY 1, 2 ORDER BY 1, 3 DESC",
            [snap]).fetchall()]
    if _has(con, "events") and con.execute("SELECT count(*) FROM events").fetchone()[0]:
        from imrl.events.extract import EXTRACTOR_VERSION as V
        R["events"] = [{"s": str(s), "src": src, "rel": rel, "cat": cat, "sub": sub, "dir": d, "conf": cf, "t": t,
                        "link": link, "ents": ents, "rv": rv}
                       for s, src, rel, cat, sub, d, cf, t, link, ents, rv in con.execute("""
            SELECT e.session_date, e.source_id, e.source_reliability, e.category, e.subcategory, e.direction,
                   e.interpretation_confidence, n.title, n.link,
                   (SELECT string_agg(DISTINCT x.entity_id, ', ') FROM event_entities x
                     WHERE x.item_id = e.item_id AND x.extractor_version = e.extractor_version),
                   (SELECT CASE WHEN bool_and(r.agrees) THEN 'agrees' WHEN count(*) > 0 THEN 'disagrees' END
                      FROM event_reviews r WHERE r.item_id = e.item_id)
            FROM events e JOIN news_items n USING (item_id)
            WHERE e.extractor_version = ? AND coalesce(e.sentiment_model, '') NOT LIKE 'skipped%'
              AND e.session_date IS NOT NULL
            ORDER BY e.session_date DESC, n.published_at_utc DESC LIMIT 1500""", [V]).fetchall()]
        R["extractor"] = V
    if _has(con, "significant_moves"):
        links = {}
        if _has(con, "event_market_links"):
            for d, iid, n, ex in con.execute("""SELECT session_date, instrument_id, count(*), arg_max(title, source_reliability = 'official')
                                                FROM event_market_links GROUP BY 1, 2""").fetchall():
                links[(d, iid)] = (n, ex)
        R["moves"] = [{"d": str(d), "label": lab, "kind": kind, "ret": _r(r, 4), "z": _r(z, 1),
                       "n": links.get((d, iid), (0, None))[0], "ex": links.get((d, iid), (0, None))[1]}
                      for d, iid, lab, kind, r, z in con.execute("""SELECT obs_date, instrument_id, coalesce(symbol, label), kind, ret, z
                         FROM significant_moves ORDER BY obs_date DESC, abs(ret) DESC LIMIT 600""").fetchall()]
    if _has(con, "alpha_runs") and con.execute("SELECT count(*) FROM alpha_runs").fetchone()[0]:
        R["alpha"] = _alpha(con)
    return R


def _alpha(con) -> dict:
    """Phase 6: the latest alpha run (verdicts, per-sample evidence, cumulative net path), its boards,
    new-listing cohorts and the locked-basket record. All numbers are computed in imrl.alpha."""
    run, as_of, n_tests = con.execute("SELECT run_id, data_as_of, n_tests FROM alpha_runs ORDER BY run_at_utc DESC LIMIT 1").fetchone()
    split = {u: str(d) for u, d in con.execute("""SELECT universe, max(end_date) FROM alpha_results
                                                  WHERE run_id = ? AND sample = 'in_sample' GROUP BY 1""", [run]).fetchall()}
    tests = []
    for sid, u, h, st, econ, why, dsr, leg in con.execute("""SELECT signal_id, universe, horizon, status, economic, explanation, dsr, leg
                                                            FROM alpha_verdicts WHERE run_id = ?""", [run]).fetchall():
        samples = {}
        for row in con.execute("""SELECT sample, start_date, end_date, n_periods, mean_ic, ic_t, ic_q, net_excess, net_ci_low,
                                         net_ci_high, net_hit, turnover, cost, ann_net_excess, q_excess, gross_excess
                                  FROM alpha_results WHERE run_id = ? AND signal_id = ? AND universe = ? AND horizon = ?""",
                               [run, sid, u, h]).fetchall():
            samples[row[0]] = {"start": str(row[1]), "end": str(row[2]), "n": row[3], "ic": _r(row[4], 4), "ic_t": _r(row[5], 2),
                               "q": _r(row[6], 3), "net": _r(row[7], 5), "lo": _r(row[8], 5), "hi": _r(row[9], 5),
                               "hit": _r(row[10], 3), "to": _r(row[11], 3), "cost": _r(row[12], 5), "ann": _r(row[13], 4),
                               "qx": [_r(x, 5) for x in (row[14] or [])], "gross": _r(row[15], 5)}
        k = -1 if leg == "top" else 0
        path = con.execute("""SELECT exit_date, q_excess, leg_cost FROM alpha_periods
                              WHERE run_id = ? AND signal_id = ? AND universe = ? AND horizon = ? ORDER BY signal_date""",
                           [run, sid, u, h]).fetchall()
        cum, acc = [], 0.0
        for d, qx, c in path:
            if qx and qx[k] is not None:
                acc += qx[k] - (c or 0.0)
            cum.append([str(d), _r(acc, 5)])
        tests.append({"sig": sid, "u": u, "h": h, "status": st, "econ": econ, "why": why, "dsr": _r(dsr, 3), "leg": leg,
                      "s": samples, "cum": cum})
    boards = {}
    mcol = "market_cap" if "market_cap" in {r[0] for r in con.execute("DESCRIBE alpha_board").fetchall()} else "NULL"
    for u, h, lvl, rank, name, comp, pct, mt, dv, rt, used, mc in con.execute(f"""
            SELECT universe, horizon, evidence_level, rank, name, composite, percentiles, median_turnover, daily_vol,
                   round_trip_cost, signals_used, {mcol} FROM alpha_board WHERE run_id = ? ORDER BY universe, horizon, rank""", [run]).fetchall():
        b = boards.setdefault(f"{u}|{h}", {"u": u, "h": h, "level": lvl, "signals": used, "rows": []})
        b["rows"].append([rank, name, _r(comp, 3), pct, _r(mt, 0), _r(dv, 4), _r(rt, 5), _r(mc, 0)])
    ipo = [[seg, bk, h, smp, n, nm, _r(m, 4), _r(med, 4), _r(net, 4), _r(lo, 4), _r(hi, 4), _r(hit, 3), _r(p10, 3), _r(p90, 3)]
           for seg, bk, h, smp, n, nm, m, med, net, lo, hi, hit, p10, p90 in con.execute("""
            SELECT segment, day1_bucket, horizon, sample, n, n_months, mean_excess, median_excess, net_excess, ci_low, ci_high,
                   hit_rate, p10, p90 FROM alpha_ipo WHERE run_id = ?""", [run]).fetchall()]
    baskets = [[str(sd), u, h, lvl, n, _r(exp, 5), str(en) if en else None, str(ex) if ex else None, _r(net, 5)]
               for sd, u, h, lvl, n, exp, en, ex, net in con.execute("""
            SELECT b.signal_date, b.universe, b.horizon, b.evidence_level, json_array_length(b.members), b.expected_net_excess,
                   o.entry_date, o.exit_date, o.net_excess
            FROM alpha_baskets b LEFT JOIN alpha_basket_outcomes o USING (basket_id) ORDER BY b.signal_date DESC""").fetchall()]
    return {"run": run, "as_of": str(as_of), "n_tests": n_tests, "split": split, "tests": tests, "boards": boards,
            "ipo": ipo, "baskets": baskets}


CONSOLE_HTML = """
<div id="tab-ind" class="tab" hidden>
<section><h2>Indicator explorer</h2>
<div class="controls">
  <label>Indicator <select id="ind-kind">
    <option value="price">Price with 50/200-session averages</option>
    <option value="dd">Drawdown from peak</option>
    <option value="vol">Volatility (rv20, rv60, EWMA)</option>
    <option value="rel">Relative strength vs Nifty 50</option>
    <option value="corr">Rolling correlation vs Nifty 50</option>
    <option value="regime">Nifty 50 regime (point-in-time)</option>
    <option value="breadth">Market breadth (NSE main board)</option>
    <option value="deriv">Derivatives: PCR and basis</option>
  </select></label>
  <label id="ind-inst-wrap">Instrument <select id="ind-inst"></select></label>
  <label id="ind-und-wrap" hidden>Underlying <select id="ind-und"></select></label>
  <div class="seg" id="ind-ranges"></div>
</div>
<div id="ind-chart" style="height:520px"></div>
<div class="sub" id="ind-note"></div>
</section>
</div>

<div id="tab-res" class="tab" hidden>
<section><h2>Period analysis</h2>
<div class="controls">
  <label>From (first session) <input type="date" id="per-start"></label>
  <label>To <input type="date" id="per-end"></label>
  <label>Group <select id="per-group"></select></label>
  <div class="seg" id="per-quick"></div>
</div>
<div id="per-summary" class="sub"></div>
<div id="per-chart" style="height:460px"></div>
<div class="sub">Return = close on the last session on or before "To" ÷ close on the last session BEFORE "From" − 1, for
series with both closes. Price indices (no dividends). Descriptive only.</div>
</section>

<section><h2>Roughness forecaster: next-session range (top 20 by p_double)</h2>
<div id="rg-meta" class="sub"></div>
<div class="tbl" id="rg-table"></div>
<div class="sub">Rough means big moves, up or down. Ranges are within the session; an overnight gap comes on top. This is not a buy or sell signal.</div>
</section>

<section><h2>Opportunity research (Phase 6): signals net of costs</h2>
<div class="controls">
  <label>Universe <select id="al-u"></select></label>
  <label>Horizon <select id="al-h"></select></label>
  <label>Verdict <select id="al-v"></select></label>
  <label>Signal <select id="al-sig"></select></label>
</div>
<div id="al-meta" class="sub"></div>
<div class="tbl" id="al-table"></div>
<div class="two">
  <div id="al-cum" style="height:340px"></div>
  <div id="al-q" style="height:340px"></div>
</div>
<div id="al-card" class="sub"></div>
<h3>Opportunity board</h3>
<div class="controls"><label>Board <select id="al-board"></select></label></div>
<div id="al-bnote" class="sub"></div>
<div class="tbl" id="al-btable"></div>
<h3>New listings: after the listing day</h3>
<div class="controls"><label>Segment <select id="al-iseg"></select></label>
  <label>Horizon <select id="al-ih"><option value="1m">1 month</option><option value="3m">3 months</option></select></label></div>
<div class="two"><div id="al-ichart" style="height:320px"></div><div class="tbl" id="al-itable"></div></div>
<h3>Locked forward baskets (paper tracking)</h3>
<div class="tbl" id="al-basket"></div>
</section>

<section><h2>Pattern research (Phase 4)</h2>
<div class="controls">
  <label>Family <select id="pat-fam"></select></label>
  <label>Verdict <select id="pat-ver"></select></label>
  <label>Hypothesis <select id="pat-hyp"></select></label>
</div>
<div id="pat-meta" class="sub"></div>
<div class="two">
  <div id="pat-chart" style="height:340px"></div>
  <div id="pat-years" style="height:340px"></div>
</div>
<div id="pat-card"></div>
<div class="tbl" id="pat-table"></div>
</section>

<div class="two">
<section><h2>Sector rotation (3-month return vs Nifty 50, at each month-end)</h2>
<div class="controls"><label>Show <select id="rot-metric"><option value="rel">Relative return</option>
<option value="rank">Rank (1 = strongest)</option></select></label></div>
<div id="rot-chart" style="height:560px"></div></section>
<section><h2>Sector correlation matrix</h2>
<div class="controls"><label>Window <select id="cm-win"><option value="250">250 sessions</option>
<option value="60">60 sessions</option></select></label></div>
<div id="cm-chart" style="height:560px"></div><div class="sub" id="cm-note"></div></section>
</div>

<section><h2>Events and same-session moves (Phase 5)</h2>
<div class="controls">
  <label>Session <select id="ev-sess"></select></label>
  <label>Category <select id="ev-cat"></select></label>
  <label>Source <select id="ev-rel"><option value="">All</option><option value="official">Official</option>
  <option value="secondary">Secondary</option></select></label>
  <label>Tone <select id="ev-dir"><option value="">All</option><option>positive</option><option>negative</option>
  <option>neutral</option><option>unclear</option></select></label>
</div>
<div class="sub" id="ev-note"></div>
<div class="two">
  <div class="tbl" id="ev-table"></div>
  <div class="tbl" id="mv-table"></div>
</div>
</section>

<section><h2>Relationship graph findings</h2>
<div class="controls"><label>Kind <select id="gf-kind"></select></label></div>
<div class="sub" id="gf-note"></div>
<div class="tbl" id="gf-table"></div>
</section>
</div>
"""

CONSOLE_JS = r"""
const R = __R__;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pctf = (v, d=2) => v === null || v === undefined ? '–' : (v >= 0 ? '+' : '') + (100 * v).toFixed(d) + '%';
const LAY = extra => Object.assign({paper_bgcolor: C.bg, plot_bgcolor: C.bg, font: {color: C.ink}, hovermode: 'x unified',
  margin: {l: 60, r: 16, t: 10, b: 40}, legend: {orientation: 'h', y: -0.15}, xaxis: {gridcolor: C.grid, type: 'date'},
  yaxis: {gridcolor: C.grid}}, extra || {});
const CFG = {displaylogo: false, responsive: true};
function fill(sel, items, keep) { const el = $(sel); const v = el.value; el.innerHTML = items.map(([val, lab, grp]) =>
  `<option value="${esc(val)}">${esc(lab)}</option>`).join(''); if (keep && [...el.options].some(o => o.value === v)) el.value = v; }

// ---------------------------------------------------------------- tabs
document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => {
  document.querySelectorAll('#tabs button').forEach(c => c.className = c === b ? 'on' : '');
  document.querySelectorAll('.tab').forEach(t => t.hidden = t.id !== b.dataset.t);
  window.dispatchEvent(new Event('resize'));
  if (b.dataset.t === 'tab-ind') drawInd(); if (b.dataset.t === 'tab-res') drawAll();
});

// ---------------------------------------------------------------- indicators
const IS = {range: '3Y'};
const ids = Object.keys(D.series).sort((a, b) => D.series[a].group.localeCompare(D.series[b].group) || D.series[a].name.localeCompare(D.series[b].name));
$('ind-inst').innerHTML = D.groups.map(g => `<optgroup label="${esc(g)}">` + ids.filter(i => D.series[i].group === g)
  .map(i => `<option value="${esc(i)}">${esc(D.series[i].name)}</option>`).join('') + '</optgroup>').join('');
$('ind-inst').value = 'NSE_IDX:NIFTY_50';
fill('ind-und', Object.keys(R.deriv || {}).map(u => [u, u]));
function window_idx() { const [a, b] = RANGES[IS.range](); const i0 = D.dates.findIndex(d => d >= a);
  return [i0 < 0 ? 0 : i0, D.dates.length - 1]; }
function nonnull(a) { return a.filter(v => v !== null && v !== undefined).length; }
function drawInd() {
  if ($('tab-ind').hidden || !last) return;
  const kind = $('ind-kind').value, iid = $('ind-inst').value, s = D.series[iid], I = R.ind[iid];
  $('ind-inst-wrap').hidden = ['regime', 'breadth', 'deriv'].includes(kind); $('ind-und-wrap').hidden = kind !== 'deriv';
  const [i0, i1] = window_idx(); const x = D.dates.slice(i0, i1 + 1); const sl = a => a.slice(i0, i1 + 1);
  let tr = [], lay = {}, note = '';
  const line = (y, name, extra) => Object.assign({x, y: sl(y), name, type: 'scatter', mode: 'lines', connectgaps: false}, extra || {});
  if (kind === 'price') {
    tr = [line(s.closes, s.name), line(I.sma50, 'SMA 50', {line: {dash: 'dot'}}), line(I.sma200, 'SMA 200', {line: {dash: 'dash'}})];
    note = `Close with simple moving averages of the last 50 and 200 closes (shown only when every close in the window exists). ${nonnull(sl(s.closes))} sessions in view.`;
  } else if (kind === 'dd') {
    tr = [line(I.dd, 'Drawdown', {fill: 'tozeroy'})]; lay = {yaxis: {gridcolor: C.grid, tickformat: '.0%'}};
    const v = sl(I.dd).filter(z => z !== null); const mn = Math.min(...v);
    note = `Close ÷ highest earlier close − 1 (peak over all stored history, not just the window). Deepest in view: ${pctf(mn, 1)}. ${v.length} sessions.`;
  } else if (kind === 'vol') {
    tr = [line(I.rv20, 'rv20'), line(I.rv60, 'rv60'), line(I.ewma, 'EWMA λ=0.94')]; lay = {yaxis: {gridcolor: C.grid, tickformat: '.0%'}};
    note = 'Annualised (×√252) standard deviation of daily log returns between consecutive sessions: last 20 / 60 returns, and an exponentially weighted estimate (restarted after gaps).';
  } else if (kind === 'rel') {
    const n = D.series['NSE_IDX:NIFTY_50'].closes; const raw = s.closes.map((v, k) => v && n[k] ? v / n[k] : null);
    const w = sl(raw); const base = w.find(v => v !== null);
    tr = [{x, y: w.map(v => v === null ? null : 100 * v / base), name: `${s.name} ÷ Nifty 50`, type: 'scatter', mode: 'lines'}];
    lay = {shapes: [{type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 100, y1: 100, line: {color: C.grid, dash: 'dot'}}]};
    note = 'Ratio of the index to Nifty 50, rebased to 100 at the first session in view. Rising = outperforming Nifty 50 over that span.';
  } else if (kind === 'corr') {
    const cc = (R.corr || {})[iid];
    if (!cc) { note = iid === 'NSE_IDX:NIFTY_50' ? 'Pick another instrument: this is correlation WITH Nifty 50.' : 'No rolling correlation stored for this series (equity indices, G-Sec and gold only).'; }
    else { tr = [line(cc['60'], '60 sessions'), line(cc['250'], '250 sessions')]; lay = {yaxis: {gridcolor: C.grid, range: [-1, 1]}};
      note = 'Pearson correlation of daily log returns with Nifty 50 over the last 60 / 250 common sessions (Phase 3, corr_rolling). A changing correlation is an observation, not a cause.'; }
  } else if (kind === 'regime') {
    const G = R.regime; if (!G) { note = 'Run `imrl analytics` to build regimes.'; }
    else {
      const col = {up_calm: 'rgba(31,122,77,.16)', up_volatile: 'rgba(31,122,77,.34)', down_calm: 'rgba(180,55,43,.14)', down_volatile: 'rgba(180,55,43,.32)'};
      const lab = sl(G.label); const shapes = []; let st = 0;
      for (let k = 1; k <= lab.length; k++) if (k === lab.length || lab[k] !== lab[st]) {
        if (lab[st]) shapes.push({type: 'rect', xref: 'x', yref: 'paper', x0: x[st], x1: x[k - 1], y0: 0, y1: 1, fillcolor: col[lab[st]], line: {width: 0}, layer: 'below'});
        st = k; }
      tr = [line(D.series['NSE_IDX:NIFTY_50'].closes, 'Nifty 50')].concat(Object.keys(col).map(k =>
        ({x: [null], y: [null], name: k, type: 'scatter', mode: 'markers', marker: {size: 12, symbol: 'square', color: col[k]}})));
      lay = {shapes};
      const cnt = {}; lab.forEach(v => { if (v) cnt[v] = (cnt[v] || 0) + 1; });
      note = 'Shading = regime: trend (close vs 200-session average) × volatility (rv20 vs its median over the previous 250 sessions). Point-in-time; a state description, not a forecast (Phase 4: no regime predicted next-month returns out of sample). In view: ' +
        Object.entries(cnt).map(([k, v]) => `${k} ${v}`).join(', ') + ' sessions.';
    }
  } else if (kind === 'breadth') {
    const B = R.breadth; if (!B) { note = 'No breadth table yet.'; }
    else { const [a] = RANGES[IS.range](); const k0 = B.dates.findIndex(d => d >= a); const k = k0 < 0 ? 0 : k0;
      const bx = B.dates.slice(k), ad = B.adv.slice(k).map((v, j) => B.dec[k + j] ? v / B.dec[k + j] : null);
      tr = [{x: bx, y: B.adv.slice(k).map((v, j) => v - B.dec[k + j]), name: 'Advances − declines', type: 'bar', marker: {color: B.adv.slice(k).map((v, j) => v >= B.dec[k + j] ? '#1f7a4d' : '#b4372b')}},
            {x: bx, y: ad, name: 'A/D ratio', type: 'scatter', mode: 'lines', yaxis: 'y2'}];
      lay = {yaxis2: {overlaying: 'y', side: 'right', gridcolor: 'rgba(0,0,0,0)', title: 'A/D ratio'}, bargap: 0};
      note = `NSE main board (series EQ, INE ISINs), advances and declines vs NSE's published previous close. History from ${B.dates[0]}; ${bx.length} sessions in view.`; }
  } else if (kind === 'deriv') {
    const u = $('ind-und').value, P = (R.deriv || {})[u];
    if (!P) { note = 'No derivatives data.'; }
    else { const [a] = RANGES[IS.range](); const k0 = P.dates.findIndex(d => d >= a); const k = k0 < 0 ? 0 : k0;
      const dx = P.dates.slice(k);
      tr = [{x: dx, y: P.pcr_near.slice(k), name: 'PCR (nearest expiry)', type: 'scatter', mode: 'lines'},
            {x: dx, y: P.pcr_all.slice(k), name: 'PCR (3 expiries)', type: 'scatter', mode: 'lines'},
            {x: dx, y: P.basis_ann.slice(k), name: 'Basis, annualised', type: 'scatter', mode: 'lines', yaxis: 'y2', line: {dash: 'dot'}}];
      lay = {yaxis2: {overlaying: 'y', side: 'right', tickformat: '.0%', gridcolor: 'rgba(0,0,0,0)', title: 'Basis (ann.)'}, yaxis: {gridcolor: C.grid, title: 'PCR (put OI ÷ call OI)'}};
      note = `${u}: put/call open-interest ratio from the SLIM option store (strikes within ±10% of spot, 3 nearest expiries), so NOT full-chain PCR; near-month future basis annualised over days to expiry. From ${P.dates[0]}; ${dx.length} sessions in view. Research only.`; }
  }
  Plotly.react('ind-chart', tr, LAY(lay), CFG); $('ind-note').textContent = note;
}
['ind-kind', 'ind-inst', 'ind-und'].forEach(i => $(i).onchange = drawInd);
(() => { const el = $('ind-ranges'); Object.keys(RANGES).forEach(v => { const b = document.createElement('button'); b.textContent = v;
  b.className = v === IS.range ? 'on' : ''; b.onclick = () => { IS.range = v; [...el.children].forEach(c => c.className = c.textContent === v ? 'on' : ''); drawInd(); };
  el.appendChild(b); }); })();

// ---------------------------------------------------------------- period analysis
fill('per-group', D.groups.map(g => [g, g]));
$('per-start').min = D.dates[0]; $('per-start').max = last; $('per-end').min = D.dates[0]; $('per-end').max = last;
function monday(iso) { const d = new Date(iso + 'T00:00:00Z'); const k = (d.getUTCDay() + 6) % 7; d.setUTCDate(d.getUTCDate() - k); return d.toISOString().slice(0, 10); }
$('per-start').value = monday(last); $('per-end').value = last;
const QUICK = {'This week': () => [monday(last), last], '1M': () => [shift(last, 1), last], '3M': () => [shift(last, 3), last],
  'YTD': () => [last.slice(0, 4) + '-01-01', last], '1Y': () => [shift(last, 12), last]};
(() => { const el = $('per-quick'); Object.keys(QUICK).forEach(v => { const b = document.createElement('button'); b.textContent = v;
  b.onclick = () => { const [a, z] = QUICK[v](); $('per-start').value = a; $('per-end').value = z; drawPeriod(); }; el.appendChild(b); }); })();
function drawPeriod() {
  const a = $('per-start').value, z = $('per-end').value; if (!a || !z || a > z) { $('per-summary').textContent = 'Pick a start on or before the end.'; return; }
  const ib = D.dates.reduce((k, d, i) => d < a ? i : k, -1), ie = D.dates.reduce((k, d, i) => d <= z ? i : k, -1);
  if (ib < 0 || ie <= ib) { $('per-summary').textContent = 'No sessions in that range (or no session before the start).'; return; }
  const ses = D.dates.slice(ib + 1, ie + 1);
  const rows = ids.filter(i => D.series[i].group === $('per-group').value).map(i => {
    const c0 = D.series[i].closes[ib], c1 = D.series[i].closes[ie]; return [D.series[i].name, c0 && c1 ? c1 / c0 - 1 : null]; })
    .filter(r => r[1] !== null).sort((p, q) => p[1] - q[1]);
  const nifty = D.series['NSE_IDX:NIFTY_50'].closes, vix = (D.series['NSE_IDX:INDIA_VIX'] || {closes: []}).closes;
  let br = '';
  if (R.breadth) { const k = R.breadth.dates.map((d, j) => d >= ses[0] && d <= ses[ses.length - 1] ? j : -1).filter(j => j >= 0);
    const adv = k.reduce((s, j) => s + R.breadth.adv[j], 0), dec = k.reduce((s, j) => s + R.breadth.dec[j], 0);
    br = k.length ? ` Breadth summed over ${k.length} sessions: ${adv.toLocaleString()} advances vs ${dec.toLocaleString()} declines.` : ''; }
  $('per-summary').innerHTML = `<b>${ses.length} session(s)</b>: ${ses[0]} → ${ses[ses.length - 1]} (base = ${D.dates[ib]} close). ` +
    `Nifty 50 ${pctf(nifty[ie] / nifty[ib] - 1)}` + (vix[ib] && vix[ie] ? `; India VIX ${vix[ib].toFixed(2)} → ${vix[ie].toFixed(2)}` : '') + '.' + br;
  Plotly.react('per-chart', [{type: 'bar', orientation: 'h', y: rows.map(r => r[0]), x: rows.map(r => r[1]),
    marker: {color: rows.map(r => r[1] >= 0 ? '#1f7a4d' : '#b4372b')}, hovertemplate: '%{y}: %{x:.2%}<extra></extra>'}],
    LAY({hovermode: 'closest', margin: {l: 200, r: 20, t: 10, b: 40}, xaxis: {gridcolor: C.grid, tickformat: '.1%'}, yaxis: {automargin: true}}), CFG);
}
['per-start', 'per-end', 'per-group'].forEach(i => $(i).onchange = drawPeriod);

// ---------------------------------------------------------------- patterns
const VTXT = {validated_oos: 'Validated out of sample', weakened_oos: 'Weaker out of sample', failed_oos: 'Failed out of sample',
  not_significant: 'Not significant in-sample', insufficient_data: 'Insufficient data', data_unavailable: 'Data not loaded'};
function fmtE(v, u) { if (v === null || v === undefined) return '–'; return u === 'coef' ? v.toFixed(2) : u === 'pp' ? (v >= 0 ? '+' : '') + (100 * v).toFixed(2) + ' pp' : pctf(v); }
function patSetup() {
  const P = R.patterns; if (!P) { $('pat-meta').textContent = 'Run `imrl patterns` to populate this panel.'; return; }
  fill('pat-fam', [['', 'All families']].concat([...new Set(P.hyps.map(h => h.family))].map(f => [f, f])));
  fill('pat-ver', [['', 'All verdicts']].concat(Object.keys(VTXT).filter(v => P.hyps.some(h => h.status === v)).map(v => [v, VTXT[v]])));
  patList();
}
function patList() {
  const P = R.patterns; const f = $('pat-fam').value, v = $('pat-ver').value;
  const H = P.hyps.filter(h => (!f || h.family === f) && (!v || h.status === v));
  fill('pat-hyp', H.map(h => [h.id, h.title]), true);
  const cnt = {}; P.hyps.forEach(h => cnt[h.status] = (cnt[h.status] || 0) + 1);
  $('pat-meta').innerHTML = `Run ${esc(P.run.slice(0, 8))}, data to ${esc(P.as_of)}. In-sample = outcome known by ${esc(P.split)} (${esc(P.short_split)} for series from Nov 2021); out-of-sample after. ` +
    Object.entries(cnt).map(([k, n]) => `${VTXT[k]}: <b>${n}</b>`).join(' · ') + '. Descriptive history, never an investment signal.';
  $('pat-table').innerHTML = '<table><thead><tr><th>Hypothesis</th><th>Family</th><th>Verdict</th><th>In-sample (q)</th><th>Out-of-sample (1-sided p)</th></tr></thead><tbody>' +
    H.map(h => { const i = h.samples.in_sample || {}, o = h.samples.out_of_sample || {};
      return `<tr data-h="${esc(h.id)}" style="cursor:pointer"><td>${esc(h.title)}</td><td>${esc(h.family)}</td><td>${VTXT[h.status]}</td>` +
        `<td>${fmtE(i.effect, h.unit)} (${i.q ?? '–'})</td><td>${fmtE(o.effect, h.unit)} (${o.p ?? '–'})</td></tr>`; }).join('') + '</tbody></table>';
  document.querySelectorAll('#pat-table tr[data-h]').forEach(r => r.onclick = () => { $('pat-hyp').value = r.dataset.h; patShow(); });
  patShow();
}
function patShow() {
  const P = R.patterns; const h = P.hyps.find(x => x.id === $('pat-hyp').value);
  if (!h) { $('pat-card').innerHTML = ''; Plotly.purge('pat-chart'); Plotly.purge('pat-years'); return; }
  const S = ['in_sample', 'out_of_sample', 'full'].filter(k => h.samples[k] && h.samples[k].effect !== null);
  const sc = h.unit === 'coef' ? 1 : 100;
  Plotly.react('pat-chart', [{type: 'scatter', mode: 'markers', x: S.map(k => k.replace('_', '-')), y: S.map(k => h.samples[k].effect * sc),
    error_y: {type: 'data', symmetric: false, array: S.map(k => (h.samples[k].hi - h.samples[k].effect) * sc), arrayminus: S.map(k => (h.samples[k].effect - h.samples[k].lo) * sc)},
    marker: {size: 11}, hovertemplate: '%{x}: %{y:.3f}<extra></extra>'}],
    LAY({hovermode: 'closest', xaxis: {type: 'category', gridcolor: C.grid}, yaxis: {gridcolor: C.grid, zeroline: true, zerolinecolor: C.ink,
      title: h.unit === 'coef' ? 'coefficient' : h.unit === 'pp' ? 'percentage points' : 'percent'},
      title: {text: 'Effect with 95% robust CI', font: {size: 13}}, margin: {l: 60, r: 16, t: 34, b: 40}}), CFG);
  Plotly.react('pat-years', [{type: 'bar', x: h.years.map(y => y[0]), y: h.years.map(y => y[1] * sc),
    marker: {color: h.years.map(y => y[1] >= 0 ? '#1f7a4d' : '#b4372b')}}],
    LAY({hovermode: 'closest', xaxis: {type: 'category', gridcolor: C.grid}, yaxis: {gridcolor: C.grid},
      title: {text: 'By calendar year (descriptive, small samples)', font: {size: 13}}, margin: {l: 60, r: 16, t: 34, b: 40}}), CFG);
  const row = k => { const s = h.samples[k]; return s ? `<tr><td>${k.replace(/_/g, '-')}</td><td>${esc(s.start)} → ${esc(s.end)}</td><td>${s.n ?? '–'}</td><td>${s.n_cond ?? '–'}</td><td>${s.n_eff ?? '–'}</td><td>${fmtE(s.effect, h.unit)}</td><td>${fmtE(s.lo, h.unit)} … ${fmtE(s.hi, h.unit)}</td><td>${s.p ?? '–'}</td><td>${s.q ?? '–'}</td></tr>` : ''; };
  $('pat-card').innerHTML = `<p><b>${esc(h.title)}</b> · <i>${VTXT[h.status]}</i>: ${esc(h.explanation)}</p>` +
    `<p class="sub"><b>Definition.</b> ${esc(h.definition)}<br><b>Effect.</b> ${esc(h.effect_label)}</p>` +
    (S.length ? '<div class="tbl"><table><thead><tr><th>Sample</th><th>Period</th><th>n</th><th>n (condition)</th><th>Independent obs</th><th>Effect</th><th>95% CI</th><th>p</th><th>q</th></tr></thead><tbody>' +
      ['in_sample', 'out_of_sample', 'full'].map(row).join('') + '</tbody></table></div>' : '') +
    `<p class="sub"><b>Limitations.</b> ${esc(h.limitations).replace(/\n/g, ' ')}<br><b>Alternative explanations.</b> ${esc(h.alternatives).replace(/\n/g, ' ')}</p>`;
}
$('pat-fam').onchange = patList; $('pat-ver').onchange = patList; $('pat-hyp').onchange = patShow;

// ---------------------------------------------------------------- rotation and correlation matrix
function drawRot() {
  const T = R.rotation; if (!T) return; const m = $('rot-metric').value;
  Plotly.react('rot-chart', [{type: 'heatmap', x: T.as_of, y: T.names, z: m === 'rel' ? T.rel.map(r => r.map(v => v === null ? null : 100 * v)) : T.rank,
    colorscale: m === 'rel' ? 'RdBu' : [[0, '#2f5d8a'], [1, '#f4e1de']], zmid: m === 'rel' ? 0 : undefined, reversescale: false,
    hovertemplate: m === 'rel' ? '%{y} · %{x}: %{z:.1f}% vs Nifty 50<extra></extra>' : '%{y} · %{x}: rank %{z}<extra></extra>', xgap: 1, ygap: 1}],
    LAY({hovermode: 'closest', margin: {l: 190, r: 10, t: 10, b: 60}, xaxis: {type: 'category'}}), CFG);
}
function drawCM() {
  const M = R.corrmat; if (!M) { $('cm-note').textContent = 'Run `imrl news` to build the graph snapshot.'; return; }
  const w = $('cm-win').value;
  Plotly.react('cm-chart', [{type: 'heatmap', x: M.names, y: M.names, z: M[w], zmin: -1, zmax: 1, colorscale: 'RdBu', reversescale: true,
    hovertemplate: '%{y} ~ %{x}: %{z:.2f}<extra></extra>'}],
    LAY({hovermode: 'closest', margin: {l: 190, r: 10, t: 10, b: 150}, xaxis: {type: 'category', tickangle: -45}, yaxis: {autorange: 'reversed'}}), CFG);
  $('cm-note').textContent = `Pearson correlation of daily log returns over the last ${w} sessions (graph snapshot ${M.snapshot}); a pair is blank if fewer than 90% of sessions are common.`;
}
$('rot-metric').onchange = drawRot; $('cm-win').onchange = drawCM;

// ---------------------------------------------------------------- events, moves, graph findings
function evSetup() {
  if (!R.events) { $('ev-note').textContent = 'Run `imrl news` to collect events.'; return; }
  const sess = [...new Set(R.events.map(e => e.s))].sort().reverse();
  fill('ev-sess', sess.map(s => [s, s > last ? `${s} (next session: published after the last close)` : s]));
  const cur = sess.find(s => s <= last); if (cur) $('ev-sess').value = cur;
  fill('ev-cat', [['', 'All categories']].concat([...new Set(R.events.map(e => e.cat))].sort().map(c => [c, c])));
  evDraw();
}
function evDraw() {
  const s = $('ev-sess').value, c = $('ev-cat').value, r = $('ev-rel').value, d = $('ev-dir').value;
  const E = R.events.filter(e => e.s === s && (!c || e.cat === c) && (!r || e.rel === r) && (!d || e.dir === d));
  $('ev-note').innerHTML = `${E.length} events (routine filings excluded; extractor ${esc(R.extractor)}). Tone = local FinBERT on headline and summary (official filings: filing-type rule), not a forecast. ` +
    'Moves on the right are <b>same-session co-occurrences, not causes</b>.';
  $('ev-table').innerHTML = '<table><thead><tr><th>Category</th><th>Tone</th><th>Conf.</th><th>Source</th><th>Entities</th><th>Headline</th><th>Review</th></tr></thead><tbody>' +
    E.slice(0, 300).map(e => `<tr><td>${esc(e.cat)}${e.sub ? ' / ' + esc(e.sub) : ''}</td><td class="${e.dir === 'positive' ? 'up' : e.dir === 'negative' ? 'down' : ''}">${esc(e.dir)}</td>` +
      `<td>${esc(e.conf)}</td><td>${esc(e.src)} (${esc(e.rel)})</td><td>${esc(e.ents || '–')}</td>` +
      `<td style="white-space:normal;min-width:320px">${e.link && /^https:\/\//.test(e.link) ? `<a href="${esc(e.link)}" target="_blank" rel="noopener noreferrer">${esc(e.t)}</a>` : esc(e.t)}</td><td>${esc(e.rv || '–')}</td></tr>`).join('') + '</tbody></table>';
  const M = (R.moves || []).filter(m => m.d === s);
  $('mv-table').innerHTML = '<table><thead><tr><th>Significant move</th><th>Return</th><th>z</th><th>Events</th><th>Example</th></tr></thead><tbody>' +
    (M.length ? M.map(m => `<tr><td>${esc(m.label)} (${esc(m.kind)})</td><td class="${m.ret >= 0 ? 'up' : 'down'}">${pctf(Math.expm1(m.ret))}</td><td>${m.z}</td><td>${m.n}</td>` +
      `<td style="white-space:normal;min-width:240px">${esc(m.ex || '–')}</td></tr>`).join('') : '<tr><td colspan="5">No significant moves stored for this session.</td></tr>') + '</tbody></table>';
}
['ev-sess', 'ev-cat', 'ev-rel', 'ev-dir'].forEach(i => $(i).onchange = evDraw);
function gfSetup() {
  if (!R.findings) { $('gf-note').textContent = 'No graph snapshot yet.'; return; }
  fill('gf-kind', [['', 'All kinds']].concat([...new Set(R.findings.map(f => f.kind))].map(k => [k, k])));
  gfDraw();
}
function gfDraw() {
  const k = $('gf-kind').value; const F = R.findings.filter(f => !k || f.kind === k);
  $('gf-note').innerHTML = `Snapshot ${esc((R.corrmat || {}).snapshot)}. Edges: ` + (R.edge_counts || []).map(([b, r, n]) => `${esc(b)} ${esc(r)} ${n}`).join(' · ') +
    '. Observed = measured; structural = published facts; hypothesised = untested channels (config/graph.yaml).';
  $('gf-table').innerHTML = '<table><thead><tr><th>Kind</th><th>Subject</th><th>Detail</th></tr></thead><tbody>' +
    F.map(f => `<tr><td>${esc(f.kind)}</td><td>${esc(f.subject)}</td><td style="white-space:normal">${esc(f.detail)}</td></tr>`).join('') + '</tbody></table>';
}
$('gf-kind').onchange = gfDraw;

// ---------------------------------------------------------------- Phase 6 opportunity research
const AV = {validated_oos: 'Validated out of sample', weakened_oos: 'Weakened out of sample', candidate_oos: 'Candidate (post-hoc tier)',
  failed_oos: 'Failed out of sample', not_significant: 'Not significant', insufficient_data: 'Insufficient data'};
function alSetup() {
  const A = R.alpha; if (!A) { $('al-meta').textContent = 'Run `imrl alpha` to populate this panel.'; return; }
  fill('al-u', [['', 'All universes']].concat([...new Set(A.tests.map(t => t.u))].map(u => [u, u])));
  fill('al-h', [['', 'All horizons']].concat([...new Set(A.tests.map(t => t.h))].map(h => [h, h])));
  fill('al-v', [['', 'All verdicts']].concat(Object.keys(AV).filter(v => A.tests.some(t => t.status === v)).map(v => [v, AV[v]])));
  fill('al-board', Object.entries(A.boards).map(([k, b]) => [k, `${b.u}, ${b.h} (${AV[b.level]})`]));
  fill('al-iseg', [...new Set(A.ipo.map(r => r[0]))].map(s => [s, s]));
  alList(); alBoard(); alIpo(); alBaskets();
}
const alKey = t => `${t.sig}|${t.u}|${t.h}`;
function alList() {
  const A = R.alpha; const u = $('al-u').value, h = $('al-h').value, v = $('al-v').value;
  const T = A.tests.filter(t => (!u || t.u === u) && (!h || t.h === h) && (!v || t.status === v))
    .sort((a, b) => ((b.s.out_of_sample || {}).net ?? -9) - ((a.s.out_of_sample || {}).net ?? -9));
  fill('al-sig', T.map(t => [alKey(t), `${t.sig}${t.leg === 'bottom' ? ' (bottom quintile)' : ''} · ${t.u} · ${t.h}`]), true);
  const cnt = {}; A.tests.forEach(t => cnt[t.status] = (cnt[t.status] || 0) + 1);
  $('al-meta').innerHTML = `Run ${esc(A.run.slice(0, 8))}, data to ${esc(A.as_of)}, ${A.n_tests} tests. ` +
    Object.entries(cnt).map(([k, n]) => `${AV[k]}: <b>${n}</b>`).join(' · ') +
    '. Net = long quintile minus the equal-weight universe per period, <b>after trading costs</b>. History of groups, not a forecast for any name.';
  $('al-table').innerHTML = '<table><thead><tr><th>Signal</th><th>Universe</th><th>Horizon</th><th>Verdict</th><th>IS IC (q)</th><th>OOS IC (t)</th><th>OOS net / period [95% CI]</th><th>OOS annual</th><th>OOS hit</th><th>Turnover</th><th>DSR</th></tr></thead><tbody>' +
    T.map(t => { const i = t.s.in_sample || {}, o = t.s.out_of_sample || {};
      return `<tr data-k="${esc(alKey(t))}" style="cursor:pointer"><td>${esc(t.sig)}${t.leg === 'bottom' ? ' (bottom)' : ''}</td><td>${esc(t.u)}</td><td>${esc(t.h)}</td><td>${AV[t.status]}</td>` +
        `<td>${i.ic ?? '–'} (${i.q ?? '–'})</td><td>${o.ic ?? '–'} (${o.ic_t ?? '–'})</td>` +
        `<td class="${(o.net ?? 0) >= 0 ? 'up' : 'down'}">${pctf(o.net)} [${pctf(o.lo)}, ${pctf(o.hi)}]</td><td>${pctf(o.ann, 1)}</td>` +
        `<td>${o.hit === null || o.hit === undefined ? '–' : Math.round(100 * o.hit) + '%'}</td><td>${o.to === null || o.to === undefined ? '–' : Math.round(100 * o.to) + '%'}</td><td>${t.dsr ?? '–'}</td></tr>`; }).join('') + '</tbody></table>';
  document.querySelectorAll('#al-table tr[data-k]').forEach(r => r.onclick = () => { $('al-sig').value = r.dataset.k; alShow(); });
  alShow();
}
function alShow() {
  const A = R.alpha; const t = A.tests.find(x => alKey(x) === $('al-sig').value);
  if (!t) { Plotly.purge('al-cum'); Plotly.purge('al-q'); $('al-card').innerHTML = ''; return; }
  const sp = A.split[t.u];
  Plotly.react('al-cum', [{x: t.cum.map(c => c[0]), y: t.cum.map(c => 100 * c[1]), mode: 'lines', name: 'cumulative net excess',
    hovertemplate: '%{x}: %{y:.2f}%<extra></extra>'}],
    LAY({title: {text: 'Cumulative net excess of the long quintile (sum of per-period %)', font: {size: 13}}, margin: {l: 60, r: 16, t: 34, b: 40},
      shapes: sp ? [{type: 'line', x0: sp, x1: sp, yref: 'paper', y0: 0, y1: 1, line: {dash: 'dot', color: C.ink}}] : [],
      annotations: sp ? [{x: sp, yref: 'paper', y: 1, text: 'in-sample | out-of-sample', showarrow: false, font: {size: 11}}] : []}), CFG);
  const S = ['in_sample', 'out_of_sample'].filter(k => t.s[k] && t.s[k].qx && t.s[k].qx.length);
  Plotly.react('al-q', S.map(k => ({type: 'bar', name: k.replace('_', '-'), x: t.s[k].qx.map((_, j) => 'Q' + (j + 1)), y: t.s[k].qx.map(v => v === null ? null : 100 * v)})),
    LAY({barmode: 'group', hovermode: 'closest', xaxis: {type: 'category', gridcolor: C.grid}, title: {text: 'Mean excess by quintile per period, before costs (%)', font: {size: 13}}, margin: {l: 60, r: 16, t: 34, b: 40}}), CFG);
  const row = k => { const s = t.s[k]; return s ? `<tr><td>${k.replace(/_/g, '-')}</td><td>${esc(s.start)} → ${esc(s.end)}</td><td>${s.n}</td><td>${s.ic ?? '–'}</td><td>${s.ic_t ?? '–'}</td><td>${pctf(s.gross)}</td><td>${pctf(s.cost)}</td><td>${pctf(s.net)}</td><td>${pctf(s.lo)} … ${pctf(s.hi)}</td><td>${pctf(s.ann, 1)}</td></tr>` : ''; };
  $('al-card').innerHTML = `<p><b>${esc(t.sig)}</b> · ${esc(t.u)} · ${esc(t.h)} · <i>${AV[t.status]}</i>: ${esc(t.why)}. Economics out of sample: ${esc(t.econ.replace(/_/g, ' '))}. DSR ${t.dsr ?? '–'} (vs the best of ${A.n_tests} tests).</p>` +
    '<div class="tbl"><table><thead><tr><th>Sample</th><th>Period</th><th>Periods</th><th>IC</th><th>IC t</th><th>Gross excess</th><th>Cost</th><th>Net excess</th><th>95% CI</th><th>Annualised net</th></tr></thead><tbody>' +
    ['in_sample', 'out_of_sample', 'full'].map(row).join('') + '</tbody></table></div>';
}
function alBoard() {
  const b = (R.alpha.boards || {})[$('al-board').value];
  if (!b) { $('al-bnote').textContent = 'No signal reached the board evidence levels in this run, so nothing is ranked.'; $('al-btable').innerHTML = ''; return; }
  $('al-bnote').innerHTML = `Evidence level: <b>${AV[b.level]}</b>. Signals: ${esc(b.signals)}. Composite = mean percentile across them (1 = strongest). ` +
    'The basket average is what history describes; single names vary far more. Not a recommendation.';
  $('al-btable').innerHTML = '<table><thead><tr><th>#</th><th>Name</th><th>Composite</th><th>Signal percentiles</th><th>Market cap (Rs cr)</th><th>Median traded value (Rs cr)</th><th>Daily vol</th><th>Round trip</th></tr></thead><tbody>' +
    b.rows.map(r => { const p = JSON.parse(r[3]); return `<tr><td>${r[0]}</td><td>${esc(r[1])}</td><td>${r[2]}</td><td>${Object.entries(p).map(([k, v]) => esc(k) + ' ' + Math.round(100 * v) + '%').join(', ')}</td>` +
      `<td>${r[7] === null || r[7] === undefined ? '–' : Math.round(r[7] / 1e7).toLocaleString()}</td>` +
      `<td>${r[4] === null ? '–' : Math.round(r[4] / 1e7).toLocaleString()}</td><td>${pctf(r[5], 1).replace('+', '')}</td><td>${pctf(r[6]).replace('+', '')}</td></tr>`; }).join('') + '</tbody></table>';
}
function alIpo() {
  const seg = $('al-iseg').value, h = $('al-ih').value; const B = ['all', 'weak', 'middle', 'strong'];
  const rows = R.alpha.ipo.filter(r => r[0] === seg && r[2] === h);
  const tr = ['in_sample', 'out_of_sample'].map(s => { const pick = B.map(b => rows.find(r => r[1] === b && r[3] === s));
    return {type: 'bar', name: s.replace('_', '-'), x: B, y: pick.map(r => r && r[6] !== null ? 100 * r[6] : null),
      error_y: {type: 'data', symmetric: false, array: pick.map(r => r && r[10] !== null ? 100 * (r[10] - r[6]) : null), arrayminus: pick.map(r => r && r[9] !== null ? 100 * (r[6] - r[9]) : null)}}; });
  Plotly.react('al-ichart', tr, LAY({barmode: 'group', hovermode: 'closest', xaxis: {type: 'category', gridcolor: C.grid},
    title: {text: 'Mean excess vs Nifty 500 after the listing-day close (%), 95% CI', font: {size: 13}}, margin: {l: 60, r: 16, t: 34, b: 40}}), CFG);
  $('al-itable').innerHTML = '<table><thead><tr><th>Bucket</th><th>Sample</th><th>n (months)</th><th>Mean</th><th>Median</th><th>Net</th><th>Hit</th><th>10th / 90th</th></tr></thead><tbody>' +
    rows.sort((a, b) => a[3].localeCompare(b[3]) || B.indexOf(a[1]) - B.indexOf(b[1])).map(r => `<tr><td>${esc(r[1])}</td><td>${esc(r[3])}</td><td>${r[4]} (${r[5]})</td><td>${pctf(r[6])}</td><td>${pctf(r[7])}</td><td>${pctf(r[8])}</td>` +
      `<td>${r[11] === null ? '–' : Math.round(100 * r[11]) + '%'}</td><td>${pctf(r[12], 0)} / ${pctf(r[13], 0)}</td></tr>`).join('') + '</tbody></table>';
}
function alBaskets() {
  const B = R.alpha.baskets;
  $('al-basket').innerHTML = B.length ? '<table><thead><tr><th>Signal date</th><th>Universe</th><th>Horizon</th><th>Evidence</th><th>Names</th><th>Expected net</th><th>Entry</th><th>Exit</th><th>Realised net</th></tr></thead><tbody>' +
    B.map(b => `<tr><td>${esc(b[0])}</td><td>${esc(b[1])}</td><td>${esc(b[2])}</td><td>${AV[b[3]] || esc(b[3])}</td><td>${b[4]}</td><td>${pctf(b[5])}</td><td>${esc(b[6] || 'pending')}</td><td>${esc(b[7] || '')}</td><td>${b[8] === null ? '' : pctf(b[8])}</td></tr>`).join('') +
    '</tbody></table>' : '<p class="sub">No baskets locked yet.</p>';
}
['al-u', 'al-h', 'al-v'].forEach(i => $(i).onchange = alList); $('al-sig').onchange = alShow;
$('al-board').onchange = alBoard; $('al-iseg').onchange = alIpo; $('al-ih').onchange = alIpo;

function rgSetup() {
  const G = R.roughness;
  if (!G || !G.rows || !G.rows.length) {
    $('rg-meta').textContent = 'Run `imrl roughness --action forecast` to populate this panel.';
    $('rg-table').innerHTML = '';
    return;
  }
  const cstates = [...new Set(G.rows.map(r => r[7]).filter(Boolean))];
  let note = `Target session: <b>${esc(G.session_date)}</b> · Layer: <b>${esc(G.layer)}</b> (${esc(G.model_version)}) · Made (UTC): ${esc(G.made_at_utc)}`;
  if (cstates.includes('partial')) note += ' · <i>Note: some meetings may be missing (partial calendar).</i>';
  if (cstates.includes('unknown')) note += ' · <i>Note: calendar unknown — fell back to price layer R1.</i>';
  $('rg-meta').innerHTML = note;
  $('rg-table').innerHTML = '<table><thead><tr><th>#</th><th>Symbol</th><th>Expected range</th><th>× normal</th><th>80% band</th><th>P(≥2× normal)</th><th>Calendar</th><th>Top drivers</th></tr></thead><tbody>' +
    G.rows.map((r, i) => `<tr><td>${i + 1}</td><td>${esc(r[0])}</td><td>${pctf(r[1], 1).replace('+', '')}</td><td>${r[2] === null ? '–' : r[2].toFixed(2) + '×'}</td>` +
      `<td>${r[3] === null || r[4] === null ? '–' : pctf(r[3], 1).replace('+', '') + ' .. ' + pctf(r[4], 1).replace('+', '')}</td>` +
      `<td>${r[5] === null ? '–' : Math.round(100 * r[5]) + '%'}</td><td>${esc(r[7])}</td>` +
      `<td style="white-space:normal;min-width:240px">${esc(r[6])}</td></tr>`).join('') +
    '</tbody></table>';
}

let resInit = false;
function drawAll() { if (!resInit) { rgSetup(); patSetup(); evSetup(); gfSetup(); alSetup(); resInit = true; } drawPeriod(); drawRot(); drawCM(); if (R.patterns) patShow(); if (R.alpha) { alShow(); alIpo(); } }
"""
