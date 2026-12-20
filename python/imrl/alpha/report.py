"""Markdown report for an alpha run: verdicts, evidence, boards, IPO cohorts, locked-basket track record."""
from __future__ import annotations

import json
from pathlib import Path

from imrl.alpha import costs, engine

LEVEL = {"validated_oos": "validated out of sample", "weakened_oos": "WEAKENED (same sign out of sample, not significant)",
         "candidate_oos": "CANDIDATE: post-hoc tier, out-of-sample evidence only; forward tracking is the test"}


def _pct(x, d=2):
    return "" if x is None else f"{x:+.{d}%}"


def _num(x, d=3):
    return "" if x is None else f"{x:+.{d}f}"


def write(settings, con, run_id: str, cfg, boards: list[dict], ipo_out: dict,
          data_notes: dict | None = None, n_eff: float | None = None) -> Path:
    as_of, n_tests = con.execute("SELECT data_as_of, n_tests FROM alpha_runs WHERE run_id = ?", [run_id]).fetchone()
    has_div = bool(data_notes and data_notes.get("dividends"))
    ret_desc = ("Stock returns are total returns (dividends reinvested on ex-date); sector indices are price returns; "
                "all returns are **net of trading costs**: " if has_div
                else "All returns are price returns (dividends excluded) and **net of trading costs**: ")
    neff_txt = f" (effective independent trials $N_{{\\text{{eff}}}} = {n_eff:.1f}$)" if n_eff is not None else ""
    L = [f"# Opportunity research, {engine.METHOD_VERSION} (data to {as_of})", "",
         "Each signal was fixed in `config/alpha.yaml` (pre-registered 2026-11-14) before it was evaluated. "
         "Positions are taken one full session after the signal and held for the horizon. " + ret_desc +
         costs.describe(cfg.costs) + ". "
         f"{n_tests} tests were run{neff_txt}, so the Deflated Sharpe Ratio (DSR) corrects for multiple testing. "
         "This is evidence about groups of instruments in the past, not a forecast for any one name and not advice.", ""]
    if data_notes:
        tr = (f"**total returns** (dividends reinvested on the ex-date: {data_notes.get('dividends', 0):,} dividends applied, "
              f"{data_notes.get('skipped_implausible_or_no_return', 0)} skipped, {data_notes.get('unmatched', 0)} not matched "
              "to a traded session)") if data_notes.get("dividends") else "price returns (no dividend data loaded)"
        L += [f"**Data.** Stock returns are {tr}. Market cap: NSE's daily mcap file from {data_notes.get('first_file') or 'n/a'}, "
              "back-cast with each stock's own price returns before its first file. Sector indices and Nifty 500 are price "
              "indices, so returns vs Nifty 500 are flattered by about the index dividend yield.", ""]

    L += ["## 1. Verdicts", "",
          "IC = Spearman rank correlation between the signal and the next-period return (0 = no information). "
          "Net excess = the long quintile minus the equal-weight universe, per period, after costs. "
          "OOS = out of sample.", "",
          "| Signal | Universe | Horizon | Verdict | In-sample IC (q) | OOS IC (t, q) | OOS net excess / period [95% CI] | OOS ann. | OOS hit | Turnover | Cost / rebalance | n IS/OOS | DSR |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = con.execute("""
        SELECT v.signal_id, v.universe, v.horizon, v.status, v.economic, v.dsr,
               i.mean_ic, i.ic_q, o.mean_ic, o.ic_t, o.ic_q, o.net_excess, o.net_ci_low, o.net_ci_high, o.ann_net_excess,
               o.net_hit, o.turnover, o.cost, i.n_periods, o.n_periods, o.leg
        FROM alpha_verdicts v
        JOIN alpha_results i ON i.run_id = v.run_id AND i.signal_id = v.signal_id AND i.universe = v.universe AND i.horizon = v.horizon AND i.sample = 'in_sample'
        JOIN alpha_results o ON o.run_id = v.run_id AND o.signal_id = v.signal_id AND o.universe = v.universe AND o.horizon = v.horizon AND o.sample = 'out_of_sample'
        WHERE v.run_id = ?
        ORDER BY CASE v.status WHEN 'validated_oos' THEN 0 WHEN 'weakened_oos' THEN 1 WHEN 'candidate_oos' THEN 2
                 WHEN 'failed_oos' THEN 3 ELSE 4 END,
                 o.net_excess DESC NULLS LAST""", [run_id]).fetchall()
    for (sid, u, h, st, econ, dsr, iic, iq, oic, oict, oq, net, lo, hi, ann, hit, to, cost, ni, no, leg) in rows:
        leg_note = "" if leg == "top" else " (bottom quintile)"
        L.append(f"| {sid}{leg_note} | {u} | {h} | {st} | {_num(iic)} ({'' if iq is None else f'{iq:.3f}'}) | "
                 f"{_num(oic)} ({'' if oict is None else f'{oict:+.2f}'}, {'' if oq is None else f'{oq:.3f}'}) | {_pct(net)} [{_pct(lo)}, {_pct(hi)}] | {_pct(ann, 1)} | "
                 f"{'' if hit is None else f'{hit:.0%}'} | {'' if to is None else f'{to:.0%}'} | {_pct(cost)} | {ni}/{no} | "
                 f"{'' if dsr is None else f'{dsr:.2f}'} |")
    L += ["", "Verdict rules (as Phase 4): BH q < 0.05 across all tests in-sample, then the same sign out of sample "
          "with one-sided p < 0.05 = validated; same sign but p >= 0.05 = weakened; opposite sign = failed. "
          "candidate = POST-HOC tier added after the first run: not significant in-sample, but the same sign out of "
          "sample with BH q < 0.05 across all out-of-sample tests and positive net excess. Its baskets are tracked "
          "forward; until they are, treat it as a hypothesis. "
          "DSR near 1 means the result is unlikely to be the luckiest of the tests; below 0.95 it is not distinguishable.", ""]

    L += ["## 2. Quintile profile out of sample (validated, weakened, candidate)", "",
          "Mean excess return per period by quintile before costs (Q1 = lowest signal). A real effect is usually monotonic.", "",
          "| Signal | Universe | Horizon | Q1 | Q2 | Q3 | Q4 | Q5 |", "|---|---|---|---|---|---|---|---|"]
    for sid, u, h, q in con.execute("""SELECT r.signal_id, r.universe, r.horizon, r.q_excess FROM alpha_results r
            JOIN alpha_verdicts v USING (run_id, signal_id, universe, horizon)
            WHERE r.run_id = ? AND r.sample = 'out_of_sample' AND v.status IN ('validated_oos', 'weakened_oos', 'candidate_oos')""", [run_id]).fetchall():
        L.append(f"| {sid} | {u} | {h} | " + " | ".join(_pct(x) for x in (q or [])) + " |")
    L.append("")

    L += ["## 3. Opportunity boards", ""]
    if not boards:
        L += ["No signal reached the evidence levels in `config/alpha.yaml`, so there is "
              "nothing to rank. That is a result, not a gap: with these signals and costs, history gives no edge.", ""]
    for b in boards:
        w_txt = (", ".join(f"{s} ({b['weights'][s]:.0%})" for s in b["signals"])
                 if b.get("weights") else ", ".join(b["signals"]))
        L += [f"### {b['universe']}, {b['horizon']} ({LEVEL[b['level']]})", "",
              f"Signals (decorrelated weights): {w_txt}. Universe today: {b['n_universe']} instruments. "
              f"Historical out-of-sample net excess of such a basket: {_pct(b['expected'])} per period "
              f"(95% per-period predictive range: [{_pct(b['ci'][0])}, {_pct(b['ci'][1])}]). "
              f"Estimated round-trip cost of this basket: {b['est_cost']:.2%}. "
              "Individual names vary far more than the basket average.", "",
              "| # | Name | Composite | Signal percentiles | Market cap (Rs cr) | Median traded value (Rs cr) | Daily vol | Round trip |",
              "|---|---|---|---|---|---|---|---|"]
        for r in b["rows"]:
            pct = ", ".join(f"{k} {v:.0%}" for k, v in r["percentiles"].items())
            mt = "" if r["median_turnover"] is None else f"{r['median_turnover'] / 1e7:,.0f}"
            dv = "" if r["daily_vol"] is None else f"{r['daily_vol']:.1%}"
            rt = "" if r["round_trip_cost"] is None else f"{r['round_trip_cost']:.2%}"
            mc = "" if r.get("market_cap") is None else f"{r['market_cap'] / 1e7:,.0f}"
            L.append(f"| {r['rank']} | {r['name']} | {r['composite']:.2f} | {pct} | {mc} | {mt} | {dv} | {rt} |")
        L.append("")

    L += ["## 4. New listings: what followed the listing day", "",
          "Entry at the listing-day close; excess vs Nifty 500. Buckets = listing-day close vs open, terciles fixed on "
          "in-sample listings. Net = after one round trip of fees and spread. Clustered by listing month.", "",
          "Mean is pulled up by a few large winners: compare it with the median and the hit rate.", "",
          "| Segment | Horizon | Bucket | Sample | n (months) | Mean excess | Median | Net (mean) | 95% CI | Hit | 10th / 90th pct |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for seg, bk, bounds, h, sample, n, nm, m, med, net, lo, hi, hit, p10, p90 in con.execute("""
            SELECT segment, day1_bucket, bucket_bounds, horizon, sample, n, n_months, mean_excess, median_excess, net_excess,
                   ci_low, ci_high, hit_rate, p10, p90 FROM alpha_ipo WHERE run_id = ?
            ORDER BY segment, horizon, CASE sample WHEN 'in_sample' THEN 0 WHEN 'out_of_sample' THEN 1 ELSE 2 END,
                     CASE day1_bucket WHEN 'all' THEN 0 WHEN 'weak' THEN 1 WHEN 'middle' THEN 2 ELSE 3 END""",
            [run_id]).fetchall():
        L.append(f"| {seg} | {h} | {bk} | {sample} | {n} ({nm}) | {_pct(m)} | {_pct(med)} | {_pct(net)} | [{_pct(lo)}, {_pct(hi)}] | "
                 f"{'' if hit is None else f'{hit:.0%}'} | {_pct(p10, 0)} / {_pct(p90, 0)} |")
    bounds = {seg: b for seg, b in ipo_out["bounds"].items()}
    L += ["", "Bucket bounds (listing-day close vs open): " +
          "; ".join(f"{seg}: weak < {b1:+.1%}, strong >= {b2:+.1%}" for seg, (b1, b2) in bounds.items()), ""]
    if ipo_out["current"]:
        L += ["Recent listings (last 45 days) and their bucket:", "", "| Listed | Symbol | Segment | Day 1 | Bucket | 1m excess so far |",
              "|---|---|---|---|---|---|"]
        for c in ipo_out["current"][:30]:
            L.append(f"| {c['list_date']} | {c['symbol']} | {c['segment']} | {_pct(c['day1_ret'], 1)} | {c['bucket']} | "
                     f"{'not yet' if c['ret_1m'] is None else _pct(c['ret_1m'], 1)} |")
        L.append("")

    L += ["## 5. Locked forward baskets (paper tracking)", "",
          "Each board's basket is locked with a SHA-256 before its entry session and scored after its horizon. "
          "This is the test that matters: results nobody could have fitted.", ""]
    rows = con.execute("""SELECT b.signal_date, b.universe, b.horizon, b.evidence_level, b.expected_net_excess,
                                 o.entry_date, o.exit_date, o.net_excess, o.within_expected_ci, json_array_length(b.members)
                          FROM alpha_baskets b LEFT JOIN alpha_basket_outcomes o USING (basket_id)
                          ORDER BY b.signal_date DESC, b.universe, b.horizon""").fetchall()
    if rows:
        L += ["| Signal date | Universe | Horizon | Evidence | Names | Expected net | Entry | Exit | Realised net | Inside CI |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for sd, u, h, lvl, exp, en, ex, net, inside, nm in rows:
            L.append(f"| {sd} | {u} | {h} | {lvl} | {nm} | {_pct(exp)} | {en or 'pending'} | {ex or ''} | "
                     f"{'' if net is None else _pct(net)} | {'' if inside is None else ('yes' if inside else 'no')} |")
        scored = [r for r in rows if r[7] is not None]
        if scored:
            L += ["", f"Scored baskets: {len(scored)}; realised net excess above zero in "
                  f"{sum(r[7] > 0 for r in scored)}; mean {_pct(sum(r[7] for r in scored) / len(scored))}. "
                  "Dozens of scored baskets are needed before this says anything."]
    else:
        L.append("No baskets yet.")
    L += ["", "## 6. Limitations", "",
          "* Five years of stock data (Nov 2021 to now): about 4 years of signal dates after the 12-month warm-up, "
          "one market cycle. Sector indices go back to 2015.",
          "* Fundamentals (book value, earnings, quality) and bid-ask quotes are not loaded, so value is only "
          "dividend yield and spreads are assumed. Market cap before a stock's first NSE mcap file is back-cast "
          "assuming constant shares.",
          "* Survivorship: delisted stocks are included up to their last trade; a missing return counts as 0, "
          "so losses at suspension or delisting can be missed.",
          "* Costs are estimates for a Rs 5 lakh position per name; larger positions cost more (square-root impact). "
          "Taxes on gains (STCG/LTCG) are not deducted.",
          "* A validated signal says a group of stocks did better on average in a period it was not fitted to. "
          "Individual names in a basket routinely lose money."]
    out = settings.reports_dir / "alpha" / f"alpha_{as_of}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out
