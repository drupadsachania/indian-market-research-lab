"""Markdown report for one pattern run, built only from the stored tables (pattern_hypotheses,
pattern_results, pattern_verdicts), so it can be regenerated for any past run."""
from __future__ import annotations

from collections import defaultdict

import duckdb

STATUS_TEXT = {
    "validated_oos": "Validated out of sample",
    "weakened_oos": "Significant in-sample, weaker out of sample",
    "failed_oos": "Failed out of sample",
    "not_significant": "Not significant in-sample",
    "insufficient_data": "Insufficient data",
    "data_unavailable": "Data not loaded",
}
ORDER = list(STATUS_TEXT)
FAMILY_TEXT = {
    "regime_forward": "Historical conditional performance: Nifty 50 regimes",
    "vix_forward": "Historical conditional performance: India VIX",
    "sector_volatility": "Sector rotation during high volatility",
    "sector_momentum": "Sector rotation: momentum",
    "calendar": "Calendar effects",
    "bonds_banks": "Regression: bond prices vs rate-sensitive sectors",
    "gold_equity": "Gold during equity weakness",
    "listings_regime": "New-listing performance by market regime",
}
COEF_FAMILIES = {"bonds_banks"}   # effects are regression coefficients, not returns


VOL_HYPS = {"regime_fwd_vol_clustering", "vix_high_fwd_vol"}   # effects in annualised volatility points


def _fmt(v, fam, signed=True):
    if v is None:
        return "–"
    if fam in VOL_HYPS:
        return f"{v * 100:+.2f} pp" if signed else f"{v * 100:.2f}%"
    if fam in COEF_FAMILIES:
        return f"{v:+.2f}" if signed else f"{v:.2f}"
    return f"{v * 100:+.2f}%" if signed else f"{v * 100:.2f}%"


def _p(v):
    return "–" if v is None else ("<0.001" if v < 0.001 else f"{v:.3f}")


def _period(r):
    return f"{r['start_date']} → {r['end_date']}" if r and r["start_date"] else "–"


def _rows(con, sql, params=()):
    cur = con.execute(sql, list(params))
    cols = [d[0] for d in cur.description]
    return [{k: (None if isinstance(v, float) and v != v else v) for k, v in zip(cols, row)} for row in cur.fetchall()]


def write(settings, con: duckdb.DuckDBPyConnection, run_id: str):
    run = _rows(con, "SELECT * FROM pattern_runs WHERE run_id = ?", [run_id])[0]
    hyps = {r["hypothesis_id"]: r for r in _rows(con, "SELECT * FROM pattern_hypotheses")}
    ver = {r["hypothesis_id"]: r for r in _rows(con, "SELECT * FROM pattern_verdicts WHERE run_id = ?", [run_id])}
    res = defaultdict(dict)
    for r in _rows(con, "SELECT * FROM pattern_results WHERE run_id = ?", [run_id]):
        res[r["hypothesis_id"]][r["sample"]] = r

    def years(hid):
        full = res[hid].get("full")
        ys = sorted((k[5:], v) for k, v in res[hid].items() if k.startswith("year:") and v["effect"] is not None)
        if not full or full["effect"] is None or not ys:
            return 0, 0, ys
        same = sum((v["effect"] > 0) == (full["effect"] > 0) for _, v in ys)
        return same, len(ys), ys

    counts = defaultdict(int)
    for v in ver.values():
        counts[v["status"]] += 1
    L = [f"# IMRL pattern research: data to {run['data_as_of']}",
         "",
         f"Run `{run_id}` ({run['method_version']}), {int(run['n_hypotheses'])} hypotheses. "
         f"**Patterns here are descriptive history: none is an investment opportunity or a forecast.**",
         "",
         f"**How to read this.** Each hypothesis was written down before its test was run. Its sample is split once, at "
         f"a fixed date: **in-sample** = outcome known on or before {run['split_date']} "
         f"({run['short_split_date']} for series that start in Nov 2021), **out-of-sample** = observed after it. "
         "Overlapping forward returns use Newey-West (HAC) standard errors; listings use errors clustered by listing month. "
         "In-sample p-values are adjusted for multiple testing within each family (Benjamini-Hochberg q). A pattern is "
         "*validated* only when it is significant in-sample (q < 0.05) **and** the out-of-sample effect has the same "
         "sign with one-sided p < 0.05. 'Independent observations' = observations ÷ horizon (or months, for "
         "listings); at least 10 per group are required in both samples.",
         "",
         "**Caveat on pre-registration.** The hypotheses were written after the Phase 3 descriptive report had been "
         "seen, but before any conditional test. The out-of-sample period is therefore not fully unseen.",
         "",
         "## Summary",
         "",
         " · ".join(f"{STATUS_TEXT[s]}: **{counts[s]}**" for s in ORDER if counts[s]),
         "",
         "| Family | Hypothesis | Verdict | In-sample effect (q) | Out-of-sample effect (one-sided p) | Years with same sign as full sample |",
         "|---|---|---|---|---|---|"]
    ids = sorted((h for h in ver if hyps[h]["family"] != "unavailable"),
                 key=lambda h: (list(FAMILY_TEXT).index(hyps[h]["family"]) if hyps[h]["family"] in FAMILY_TEXT else 99,
                                ORDER.index(ver[h]["status"]), h))
    for h in ids:
        fam = h if h in VOL_HYPS else hyps[h]["family"]
        i, o = res[h].get("in_sample"), res[h].get("out_of_sample")
        same, ny, _ = years(h)
        L.append(f"| {FAMILY_TEXT.get(hyps[h]['family'], fam)} | {hyps[h]['title']} | {STATUS_TEXT[ver[h]['status']]} | "
                 f"{_fmt(i and i['effect'], fam)} ({_p(i and i['q_value'])}) | "
                 f"{_fmt(o and o['effect'], fam)} ({_p(o and o['p_value'])}) | {f'{same}/{ny}' if ny else '–'} |")

    notable = [h for h in ids if ver[h]["status"] in ("validated_oos", "weakened_oos", "failed_oos")]
    L += ["", "## What stands out", ""]
    if not notable:
        L.append("Nothing was significant in-sample after the multiple-testing adjustment.")
    for h in notable:
        fam = h if h in VOL_HYPS else hyps[h]["family"]
        i, o = res[h]["in_sample"], res[h]["out_of_sample"]
        L.append(f"* **{hyps[h]['title']}**: {STATUS_TEXT[ver[h]['status']].lower()}. In-sample "
                 f"{_fmt(i['effect'], fam)} (q {_p(i['q_value'])}, {_period(i)}); out-of-sample {_fmt(o['effect'], fam)} "
                 f"(one-sided p {_p(o['p_value'])}, {_period(o)}).")
    n_ns = counts["not_significant"]
    L.append(f"* {n_ns} hypotheses showed no significant in-sample effect after the BH adjustment. A null result is "
             "a result: those relationships are not reliable in this decade of NSE data at these horizons.")

    L += ["", "## Hypotheses in detail"]
    cur = None
    for h in ids:
        hy, fam = hyps[h], hyps[h]["family"]
        if fam != cur:
            cur = fam
            L += ["", f"### {FAMILY_TEXT.get(fam, fam)}"]
        fam = h if h in VOL_HYPS else fam
        L += ["", f"#### {hy['title']}  (`{h}`)", "",
              f"* **Description:** {hy['definition']}",
              f"* **Effect measured:** {hy['effect_label']}."]
        i, o, f = res[h].get("in_sample"), res[h].get("out_of_sample"), res[h].get("full")
        L.append(f"* **Sample and period:** in-sample n = {i['n'] if i else 0} ({_period(i)}); out-of-sample "
                 f"n = {o['n'] if o else 0} ({_period(o)}); full n = {f['n'] if f else 0} ({_period(f)}).")
        L += ["* **Statistical evidence:**", "",
              "  | Sample | n | n (condition) | Independent obs | Mean (condition) | Mean (other) | Effect | 95% CI (robust SE) | 95% bootstrap | p | q |",
              "  |---|---|---|---|---|---|---|---|---|---|---|"]
        for lab, r in (("In-sample", i), ("Out-of-sample", o), ("Full", f)):
            if not r:
                continue
            L.append(f"  | {lab} | {r['n']} | {r['n_condition'] if r['n_condition'] is not None else '–'} | "
                     f"{'–' if r['n_effective'] is None else f'{r['n_effective']:.1f}'} | "
                     f"{_fmt(r['mean_condition'], fam)} | {_fmt(r['mean_other'], fam)} | {_fmt(r['effect'], fam)} | "
                     f"{_fmt(r['ci_low'], fam)} … {_fmt(r['ci_high'], fam)} | "
                     f"{_fmt(r['boot_low'], fam)} … {_fmt(r['boot_high'], fam)} | "
                     f"{_p(r['p_value'])}{' (1-sided)' if lab == 'Out-of-sample' and r['p_value'] is not None else ''} | "
                     f"{_p(r['q_value'])} |")
        method = next((r["se_method"] for r in (i, f, o) if r and r["se_method"]), "")
        same, ny, ys = years(h)
        L.append("")
        if method:
            L.append(f"  Standard errors: {method}.")
        if ny:
            L.append(f"  By calendar year (descriptive, small samples): same sign as the full-sample effect in {same} of {ny} years ("
                     + ", ".join(f"{y} {_fmt(v['effect'], fam)}" for y, v in ys) + ").")
        L.append(f"* **Out-of-sample status:** {STATUS_TEXT[ver[h]['status']]}. {ver[h]['explanation']}.")
        L.append("* **Limitations:** " + " ".join(x if x.endswith(".") else x + "." for x in hy["limitations"].split("\n")))
        L.append("* **Alternative explanations:** " + " ".join(
            x if x.endswith(".") else x + "." for x in hy["alternatives"].split("\n")))

    gaps = [h for h in ver if hyps[h]["family"] == "unavailable"]
    L += ["", "## Not testable yet (data not loaded)", "",
          "These research questions from the project brief need series that are not loaded. They are registered so "
          "the gap stays visible; nothing is approximated with invented data.", "",
          "| Question | What is needed |", "|---|---|"]
    for h in sorted(gaps):
        L.append(f"| {hyps[h]['title']} | {ver[h]['explanation']} |")
    out = settings.reports_dir / "patterns" / f"patterns_{run['data_as_of']}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out
