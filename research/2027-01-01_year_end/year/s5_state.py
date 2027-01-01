"""Section 6: market state on 24 Dec 2026, stored tables checked against raw prices. Also independent checks of index closes."""
from panel import *
c = con(); out = {}; one = lambda s, *a: c.execute(s, list(a)).fetchone()
d, p, h, l = series(c, "NSE_IDX:NIFTY_50"); i = d.index(Y1); r = np.diff(np.log(p)); rv = np.array([np.nan] * 20 + [r[j - 20:j].std(ddof=1) * math.sqrt(252) for j in range(20, len(p))])
st = one("SELECT close,sma200,rv20,rv20_median,regime FROM regime_daily WHERE obs_date=?", Y1)
out["trend"] = dict(close=p[i], sma50=p[i - 49:i + 1].mean(), sma200=p[i - 199:i + 1].mean(), vs_sma50=p[i] / p[i - 49:i + 1].mean() - 1, vs_sma200=p[i] / p[i - 199:i + 1].mean() - 1, rv20=rv[i], rv20_median250=float(np.median(rv[i - 250:i])), stored=st,
    stored_matches=bool(abs(st[1] - p[i - 199:i + 1].mean()) < .01 and abs(st[2] - rv[i]) < 1e-6), rv20_share_below_2016_2025=float(np.nanmean(rv[[j for j, x in enumerate(d) if 2016 <= x.year < 2026]] < rv[i])))
rg = c.execute("SELECT obs_date,regime,trend FROM regime_daily WHERE obs_date>? ORDER BY 1", [Y0]).fetchall(); cnt = {}
for x in rg: cnt[x[1]] = cnt.get(x[1], 0) + 1
out["regime_days"] = cnt; ch = [(rg[j][0], rg[j][2]) for j in range(1, len(rg)) if rg[j][2] != rg[j - 1][2]]; out["trend_changes"] = ch
out["days_below_sma200"] = sum(x[2] == "down" for x in rg); out["hmm"] = one("SELECT p_stressed,state_label FROM hmm_regime_daily WHERE obs_date=?", Y1); out["hmm_stressed_days"] = one("SELECT count(*) FROM hmm_regime_daily WHERE state_label<>'calm' AND year(obs_date)=2026")[0]
out["hmm_labels"] = c.execute("SELECT state_label,count(*) FROM hmm_regime_daily WHERE year(obs_date)=2026 GROUP BY 1").fetchall()
out["india_vix"] = one("SELECT close FROM price_bars WHERE instrument_id='NSE_IDX:INDIA_VIX' AND obs_date=?", Y1)[0]
for k, v in out.items(): print(k, v)
# breadth from the panel
P = load(); D = P["days"]; L = np.log1p(np.nan_to_num(P["ret"])); cum = np.exp(np.cumsum(L, axis=0)); has = ~np.isnan(P["A"]["close"]); bm = {}
for t in [j for j in range(len(D)) if D[j] >= dt.date(2025, 12, 31) and (j == len(D) - 1 or D[j].month != D[j + 1].month)]:
    U = liquid(P, t); w = has[t - 199:t + 1].sum(0) >= 190; m = U & w; x = cum[t - 199:t + 1]; hi = (cum[max(0, t - 251):t + 1] * np.where(has[max(0, t - 251):t + 1], 1, 0)).max(0)
    bm[str(D[t])] = dict(n=int(m.sum()), above_200d=float((cum[t] > x.mean(0))[m].mean()), within_5pct_of_52w_high=float((cum[t] >= .95 * hi)[m].mean()), down_20pct_from_high=float((cum[t] <= .8 * hi)[m].mean()), down_30pct_from_high=float((cum[t] <= .7 * hi)[m].mean()))
out["breadth_month_ends"] = bm
for k, v in bm.items(): print(k, {a: round(b, 3) for a, b in v.items()})
# breadth table check for three days
for x in ("2026-12-24", "2026-03-30", "2026-04-08"):
    t = D.index(dt.date.fromisoformat(x)); e = P["ser"][t] == "EQ"; pc = P["A"]["pc"][t]; cl = P["A"]["close"][t]; print("adv/dec", x, int((cl[e] > pc[e]).sum()), int((cl[e] < pc[e]).sum()), one("SELECT advances,declines FROM breadth_daily WHERE obs_date=?", x))
nb = c.execute("SELECT obs_date,net_breadth,advances,declines FROM breadth_daily WHERE year(obs_date)=2026 ORDER BY 1").fetchall(); out["adv_gt_dec_days"] = sum(x[2] > x[3] for x in nb); out["breadth_n"] = len(nb); out["best_breadth"] = max(nb, key=lambda x: x[1]); out["worst_breadth"] = min(nb, key=lambda x: x[1]); print(out["adv_gt_dec_days"], len(nb), out["best_breadth"], out["worst_breadth"])
# valuations: recompute percentiles, whole history and since NSE's P/E changed basis on 31 Mar 2021 (visible as a one-day drop)
val = {}
q = """SELECT obs_date,value FROM observations WHERE series_id=? AND value IS NOT NULL QUALIFY row_number() OVER (PARTITION BY obs_date ORDER BY vintage DESC)=1 ORDER BY 1"""
for k in ("NIFTY_50", "NIFTY_NEXT_50", "NIFTY_500", "NIFTY_MIDCAP_150", "NIFTY_SMALLCAP_250", "NIFTY_BANK", "NIFTY_IT", "NIFTY_FMCG", "NIFTY_PHARMA", "NIFTY_AUTO", "NIFTY_METAL", "NIFTY_REALTY", "NIFTY_ENERGY", "NIFTY_FIN_SERVICES", "NIFTY_PSU_BANK"):
    v = {}; stv = one("SELECT pe,pb,div_yield,pe_pct,pb_pct,dy_pct FROM index_valuations_latest WHERE instrument_id=?", "NSE_IDX:" + k)
    for j, m in enumerate(("PE", "PB", "DIV_YIELD")):
        s = c.execute(q, [f"NSE_IDX:{k}:{m}"]).fetchall(); x = np.array([z[1] for z in s]); dd = [z[0] for z in s]; n = np.array([z >= dt.date(2021, 3, 31) for z in dd]); b = dict(s)
        v[m] = dict(now=x[-1], date=dd[-1], end_2025=b.get(Y0), pct_all=float((x <= x[-1]).mean()), pct_since_apr2021=float((x[n] <= x[-1]).mean()), median_since_apr2021=float(np.median(x[n])), low_2026=float(min(z[1] for z in s if z[0].year == 2026)), low_2026_date=min((z for z in s if z[0].year == 2026), key=lambda z: z[1])[0], stored=(stv[j], stv[j + 3]), break_30to31mar2021=(b.get(dt.date(2021, 3, 30)), b.get(dt.date(2021, 3, 31))))
    px = one("SELECT (SELECT close FROM price_bars WHERE instrument_id=? AND obs_date=?)/(SELECT close FROM price_bars WHERE instrument_id=? AND obs_date=?)", "NSE_IDX:" + k, Y1, "NSE_IDX:" + k, Y0)[0]
    v["price_change"] = px - 1; v["pe_change"] = v["PE"]["now"] / v["PE"]["end_2025"] - 1; v["implied_eps_change"] = px / (1 + v["pe_change"]) - 1; val[k] = v
    print(f"{k:20} PE {v['PE']['end_2025']} -> {v['PE']['now']} pct all {v['PE']['pct_all']:.0%} (stored {v['PE']['stored'][1]:.0%}) since21 {v['PE']['pct_since_apr2021']:.0%} med {v['PE']['median_since_apr2021']} | PB {v['PB']['now']} {v['PB']['pct_all']:.0%}/{v['PB']['pct_since_apr2021']:.0%} brk {v['PB']['break_30to31mar2021']} | DY {v['DIV_YIELD']['now']} {v['DIV_YIELD']['pct_since_apr2021']:.0%} | price {v['price_change']:.1%} pe {v['pe_change']:.1%} eps {v['implied_eps_change']:.1%} low PE {v['PE']['low_2026']} {v['PE']['low_2026_date']}")
out["valuations"] = val
# independent check of index closes: the spot price NSE prints in the F&O file
chk = {}
for u, k in (("NIFTY", "NIFTY_50"), ("BANKNIFTY", "NIFTY_BANK"), ("NIFTYNXT50", "NIFTY_NEXT_50")):
    for x in (Y0, Y1):
        f = one("SELECT max(underlying_price),min(underlying_price),count(*) FROM fo_bars WHERE underlying=? AND obs_date=? AND underlying_price>0", u, x); chk[f"{k} {x}"] = (f, one("SELECT close FROM price_bars WHERE instrument_id=? AND obs_date=?", "NSE_IDX:" + k, x)[0])
out["fo_spot_check"] = chk
for k, v in chk.items(): print(k, v)
print("F&O on 1 Feb 2026:", one("SELECT count(*) FROM fo_bars WHERE obs_date='2026-02-01'"))
for x in ("2026-10-23", "2026-02-03", "2026-01-20", "2026-09-15"):
    j = d.index(dt.date.fromisoformat(x)); print(x, "nifty", round(p[j] / p[j - 1] - 1, 4), one("SELECT advances,declines FROM breadth_daily WHERE obs_date=?", x))
save("state", out)
