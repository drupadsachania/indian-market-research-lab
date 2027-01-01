"""Section 3: breadth, dispersion and concentration of 2026 stock returns."""
from panel import *
c = con(); P = load(); d = P["days"]; J = json.load(open(os.path.join(HERE, "year_2026.json"), encoding="utf-8"))
n500 = J["index"]["indices"]["NIFTY_500"]["ret"]; S = year_stats(P, 2026, n500); t0, t1 = S["t0"], S["t1"]; K, yr = S["keep"], S["yr"]
assert d[t0] == Y0 and d[t1] == Y1
name = [next(str(x) for x in P["sym"][:t1 + 1, n][::-1] if x) for n in K]; out = {"stats": S["stats"], "excluded": S["excluded"]}
print(S["stats"]); print("stopped", [(name[list(K).index(n)], str(d[np.flatnonzero(P['ser'][:, n] != '').max()])) for n in S["stopped"]])
out["stopped"] = [(name[list(K).index(n)], d[np.flatnonzero(P["ser"][:, n] != "").max()], float(yr[list(K).index(n)])) for n in S["stopped"]]
# check A: chain returns_daily (validated) + the 1 Feb move implied by NSE's published previous close
rs = P["A"]["rs"][t0 + 1:t1 + 1][:, K]; tf = d.index(dt.date(2026, 2, 2)); feb = P["A"]["pc"][tf, K] / P["A"]["close"][tf - 1, K] - 1
ch = np.prod(1 + np.nan_to_num(rs), axis=0); chain_raw = ch - 1; chain = ch * (1 + np.nan_to_num(feb)) - 1
nomiss = (~np.isnan(rs)).all(0)
df = np.abs(chain - yr)
out["check_chain"] = dict(n=len(K), full_rows=int(nomiss.sum()), within_0_1pp=int((df < .001).sum()), within_0_1pp_full=int((df[nomiss] < .001).sum()),
    median_raw_gap=float(np.median(chain_raw - yr)), raw_share_up=float((chain_raw > 0).mean()), raw_median=float(np.median(chain_raw)))
print("check", out["check_chain"]); print("worst mismatches", [(name[i], round(yr[i], 3), round(chain[i], 3), int(np.isnan(rs[:, i]).sum())) for i in np.argsort(-df)[:12]])
o = np.argsort(-yr)
out["top20"] = [(name[i], float(yr[i])) for i in o[:20]]; out["bottom20"] = [(name[i], float(yr[i])) for i in o[::-1][:20]]
print("top", [(a, round(b, 2)) for a, b in out["top20"]]); print("bottom", [(a, round(b, 2)) for a, b in out["bottom20"]])
mx = np.abs(np.nan_to_num(P["ret"][t0 + 1:t1 + 1][:, K])).max(0)
print("largest 1-day move among top/bottom 20", [(name[i], round(float(mx[i]), 2)) for i in list(o[:20]) + list(o[-20:]) if mx[i] > .21])
# concentration in rupees: 31 Dec 2025 market value x 2026 return
cap = dict(c.execute("SELECT symbol, max(market_cap) FROM market_cap_daily WHERE obs_date=? AND series IN ('EQ','BE','BZ') GROUP BY 1", [Y0]).fetchall())
s0 = [str(P["sym"][t0, n]) for n in K]; mc = np.array([cap.get(s, np.nan) for s in s0]); ok = ~np.isnan(mc); dv = mc * yr; dv[~ok] = 0
g = np.sort(dv[dv > 0])[::-1]; l = np.sort(dv[dv < 0]); oo = np.argsort(-dv)
out["rupees"] = dict(n_with_cap=int(ok.sum()), start_cap_lakh_cr=float(np.nansum(mc) / 1e12), net_lakh_cr=float(dv.sum() / 1e12), capw_ret=float(dv.sum() / np.nansum(mc)), gains=float(g.sum() / 1e12), losses=float(l.sum() / 1e12),
    top10_share_gains=float(g[:10].sum() / g.sum()), top50_share_gains=float(g[:50].sum() / g.sum()), n_half_gains=int(np.searchsorted(np.cumsum(g), g.sum() / 2) + 1), n_gainers=len(g),
    top10_share_losses=float(l[:10].sum() / l.sum()), n_half_losses=int(np.searchsorted(np.cumsum(-l), -l.sum() / 2) + 1),
    top=[(name[i], float(dv[i] / 1e12), float(yr[i])) for i in oo[:10]], bottom=[(name[i], float(dv[i] / 1e12), float(yr[i])) for i in oo[::-1][:10]])
print(json.dumps(out["rupees"], default=clean))
# market cap check: issue size x close
print("cap check", c.execute("SELECT count(*), sum((abs(market_cap/(issue_size*close)-1)>0.001)::int) FROM market_cap_daily WHERE obs_date=? AND series='EQ'", [Y0]).fetchall())
# by size third (turnover) and sector via current Nifty 500 industry
tv = np.nanmedian(P["A"]["turn"][t0 - 59:t0 + 1][:, K], axis=0); q = np.quantile(tv, [1 / 3, 2 / 3]); 
out["by_turnover_third"] = {k: dict(n=int(m.sum()), median=float(np.median(yr[m])), share_up=float((yr[m] > 0).mean())) for k, m in (("least traded", tv <= q[0]), ("middle", (tv > q[0]) & (tv <= q[1])), ("most traded", tv > q[1]))}
ind = dict(c.execute("SELECT isin, any_value(industry) FROM index_constituents GROUP BY 1").fetchall()); isn = [next(str(x) for x in P["iid"][:, n][::-1] if x) for n in K]
I = np.array([ind.get(x) or "" for x in isn]); out["by_industry"] = {k: dict(n=int((I == k).sum()), median=float(np.median(yr[I == k])), share_up=float((yr[I == k] > 0).mean())) for k in sorted(set(I)) if k and (I == k).sum() >= 8}
print(out["by_turnover_third"]); print(sorted([(round(v["median"], 3), v["n"], k) for k, v in out["by_industry"].items()], reverse=True))
m5 = I != ""; out["current_n500_members"] = dict(n=int(m5.sum()), share_up=float((yr[m5] > 0).mean()), median=float(np.median(yr[m5])))
print("members now", out["current_n500_members"], "non-members", float((yr[~m5] > 0).mean()), float(np.median(yr[~m5])))
# sensitivity: keep excluded names, 1 Jan start universe at year end
U1 = np.flatnonzero(liquid(P, t1) & ~np.isnan(P["A"]["close"][t0])); r1 = np.prod(1 + np.nan_to_num(P["ret"][t0 + 1:t1 + 1][:, U1]), axis=0) - 1
out["sens_year_end_universe"] = dict(n=len(U1), share_up=float((r1 > 0).mean()), median=float(np.median(r1)), beat=float((r1 > n500).mean())); print("year-end universe (hindsight)", out["sens_year_end_universe"])
# drawdown inside the year
CP = np.cumprod(np.vstack([np.ones(len(K)), 1 + np.nan_to_num(P["ret"][t0 + 1:t1 + 1][:, K])]), axis=0); dd = (CP / np.maximum.accumulate(CP) - 1).min(0)
out["stock_drawdown"] = dict(median=float(np.median(dd)), share_over_20=float((dd <= -.2).mean()), share_over_30=float((dd <= -.3).mean()), share_over_50=float((dd <= -.5).mean())); print(out["stock_drawdown"])
h = {}
for y in range(2017, 2026):
    p = os.path.join(TMP, f"breadth_{y}.json")
    if os.path.exists(p): h[y] = json.load(open(p))
h[2026] = S["stats"]; out["history"] = h
for y, s in h.items(): print(y, s["n"], s["n_excluded"], *(round(s[k], 3) for k in ("nifty500", "median", "share_up", "share_beat_n500", "spread_p90_p10", "top_tenth_mean", "bottom_tenth_mean")))
save("breadth", out)
