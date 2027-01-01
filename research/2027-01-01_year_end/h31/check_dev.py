"""Checks on the real development data, after the development run (nothing here feeds a gate; no date after DEV_CUTOFF is read).

1  R1 forecasts equal the package's walk-forward wherever it makes one; they do not change when later data is removed.
2  Gross daily returns rebuilt from the recorded trade weights with separate SQL and plain dictionaries.
3  What the held bars without a return row are, and the gates if NSE's published previous close is used for them instead of 0.
4  Significance of the part not explained by the equal-weight portfolio (not registered; description only)."""
import json
from datetime import date

import duckdb
import numpy as np
import yaml

import h31 as H

res, x = H.run("development", permutations=0, log=lambda *_: None)
old = json.loads((H.HERE / "development_results.json").read_text(encoding="utf-8"))
out = {"same_as_saved_run": old["gates"] == res["gates"] and old["portfolios"] == res["portfolios"]}
p, y, bars, sims = x["panel"], x["yhat"], x["bars"], x["sims"]
con = duckdb.connect(str(H.DB), read_only=True, config={"threads": 3, "memory_limit": "4GB"})

w = H.M.run_walkforward(p, "R1", score_start=date(2018, 2, 9), score_end=H.DEV_CUTOFF, min_scored_for_pools=10 ** 9)["y_hat"]
m = np.isfinite(w)
out["1_package"] = {"rows": int(m.sum()), "max_abs_difference": float(np.abs(w[m] - y[m]).max()), "rows_only_here": int((np.isfinite(y) & ~m).sum())}
ok = np.isfinite(y) & np.isfinite(p["y_next"])
act, base = p["y_next"][ok], p["L_21"][ok]
out["1_r2"] = {"R1": float(1 - ((act - y[ok]) ** 2).mean() / act.var()), "L_21": float(1 - ((act - base) ** 2).mean() / act.var())}
cut = date(2020, 3, 20)
p2 = H.load_panel(con, cut)
y2, _ = H.r1_forecasts(p2, H.DEV_FIRST_SIGNAL)
full = dict(zip(zip(p["session_date"], p["instrument_id"]), y))
d = np.array([v - full[k] for k, v in zip(zip(p2["session_date"], p2["instrument_id"]), y2) if np.isfinite(v)])
out["1_later_data_removed"] = {"cut": str(cut), "rows": len(d), "max_abs_difference": float(np.abs(d).max())}

raw = {}
for i, day, r in con.execute("""SELECT split_part(instrument_id, ':', 3), obs_date, ret_simple FROM returns_daily
        WHERE split_part(instrument_id, ':', 2) IN ('EQ', 'BE', 'BZ') AND quality = 'validated' AND obs_date BETWEEN DATE '2018-02-01' AND ?""",
                             [H.DEV_CUTOFF]).fetchall():
    raw.setdefault(i, {})[day] = r
days = sorted({k for v in raw.values() for k in v})
for name in H.NAMES:
    sim, worst = sims[name], 0.0
    for j, r in enumerate(sim["rebal"]):
        a = bars["dates"][r["s"]]
        b = bars["dates"][sim["rebal"][j + 1]["s"]] if j + 1 < len(sim["rebal"]) else bars["dates"][-1]
        end = sum(wi * np.prod([1 + raw.get(bars["isins"][c], {}).get(q, 0.0) for q in days if a < q <= b]) for c, wi in zip(r["cols"], r["w"]))
        i0 = r["s"] - sim["rebal"][0]["s"]
        n = bars["dates"].index(b) - r["s"]
        worst = max(worst, abs(end / sum(r["w"]) - np.prod(1 + sim["gross"][i0 + 1:i0 + 1 + n])))
    out[f"2_rebuilt_{name}_largest_5day_difference"] = float(worst)

pub = {(i, q): (s, c / v - 1) for i, q, s, c, v in con.execute("""SELECT e.isin, e.obs_date, e.series, b.close, e.prev_close_published FROM cm_bar_extras e
        JOIN price_bars b USING (instrument_id, obs_date) LEFT JOIN returns_daily r USING (instrument_id, obs_date)
        WHERE r.instrument_id IS NULL AND e.series IN ('EQ', 'BE', 'BZ') AND e.prev_close_published > 0 AND e.obs_date BETWEEN DATE '2018-02-01' AND ?""",
                                                                [H.DEV_CUTOFF]).fetchall()}
con.close()
r3, hits, k = bars["r"].copy(), [], {v: j for j, v in enumerate(bars["isins"])}
row = {q: s for s, q in enumerate(bars["dates"])}
for (i, q), (s, v) in pub.items():
    if i in k and q in row and bars["bad"][row[q], k[i]] == 2:
        r3[row[q], k[i]] = (1 + r3[row[q], k[i]]) * (1 + v) - 1
        hits.append((s, round(v, 3)))
cfg = yaml.safe_load((H.REPO / "config" / "alpha.yaml").read_text(encoding="utf-8"))["costs"]
s3 = {n: H.simulate({**bars, "r": r3}, x["inputs"], n, cfg) for n in H.NAMES}
out["3_bars_without_return_row"] = {"by_series": {s: sum(h[0] == s for h in hits) for s in ("EQ", "BE", "BZ")},
                                    "mean_published_return": float(np.mean([h[1] for h in hits])), "gates_with_published_base": H.gates(s3),
                                    "net_cagr": {n: H.describe(s3[n])["net_cagr"] for n in H.NAMES}}
ew = sims["EW"]["net"]
from imrl.patterns import stats  # noqa: E402
out["4_alpha_to_EW"] = {n: dict(zip(("per_year", "newey_west_t"), (float(o.beta[0] * 252), float(o.t[0]))))
                        for n in ("FC", "TR") for o in [stats.ols(sims[n]["net"], np.column_stack([np.ones(len(ew)), ew]))]}
out["4_gross_vol"] = {n: H.vol(sims[n]["gross"]) for n in H.NAMES}
(H.HERE / "development_checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
