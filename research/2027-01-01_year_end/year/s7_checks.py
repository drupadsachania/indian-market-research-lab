"""Cross-checks and the effect of the special sessions the database never loaded."""
from panel import *
c = con(); out = {}; P = load(); d = P["days"]; A = P["A"]; J = json.load(open(os.path.join(HERE, "year_2026.json"), encoding="utf-8"))
# 1. missed sessions: NSE's published previous close is that of a session we do not hold
ms = []
for day, missed in (("2023-11-13", "2023-11-12"), ("2024-01-23", "2024-01-20"), ("2024-03-04", "2024-03-02"), ("2024-05-21", "2024-05-18"), ("2025-02-03", "2025-02-01"), ("2026-02-02", "2026-02-01")):
    r = c.execute("""WITH a AS (SELECT instrument_id,obs_date,source_id,prev_close_published pc FROM cm_bar_extras WHERE obs_date=? AND series='EQ' AND isin LIKE 'INE%'),
      b AS (SELECT p.instrument_id,p.close,p.turnover FROM price_bars p WHERE p.obs_date=(SELECT max(obs_date) FROM cm_bar_extras WHERE obs_date<?) AND p.turnover>=5e7)
      SELECT pc/close-1 FROM a JOIN b USING(instrument_id) WHERE pc>0""", [day, day]).fetchall(); x = np.array([z[0] for z in r]); x = x[np.abs(x) < .25]
    i = c.execute("SELECT count(*) FROM price_bars WHERE instrument_id='NSE_IDX:NIFTY_50' AND obs_date=?", [missed]).fetchone()[0]
    ms.append(dict(missed=missed, n=len(x), mean=float(x.mean()), median=float(np.median(x)), mean_abs=float(np.abs(x).mean()), index_bar_held=bool(i))); print(ms[-1])
out["missed_sessions"] = ms
# 2. second source for stock closes: the market-cap file
for x in (Y0, Y1): print(x, c.execute("""SELECT count(*), sum((abs(m.close-b.close)<=0.0501)::int) FROM market_cap_daily m JOIN cm_bar_extras e ON e.symbol=m.symbol AND e.series=m.series AND e.obs_date=m.obs_date JOIN price_bars b USING(instrument_id,source_id) WHERE b.obs_date=m.obs_date AND m.obs_date=? AND m.series='EQ'""", [x]).fetchone())
out["mcap_file_close_match"] = {str(x): c.execute("""SELECT count(*), sum((abs(m.close-b.close)<=0.0501)::int) FROM market_cap_daily m JOIN cm_bar_extras e ON e.symbol=m.symbol AND e.series=m.series AND e.obs_date=m.obs_date JOIN price_bars b USING(instrument_id,source_id) WHERE b.obs_date=m.obs_date AND m.obs_date=? AND m.series='EQ'""", [x]).fetchone() for x in (Y0, Y1)}
print("cap mismatch", c.execute("SELECT symbol,issue_size,close,market_cap, market_cap/(issue_size*close) FROM market_cap_daily WHERE obs_date=? AND series='EQ' AND abs(market_cap/(issue_size*close)-1)>0.001 ORDER BY market_cap DESC LIMIT 5", [Y0]).fetchall())
# 3. Nifty 50 volatility if the 1 Feb move were split out (estimate)
D, p, _, _ = series(c, "NSE_IDX:NIFTY_50"); i0, i1 = D.index(Y0), D.index(Y1); r = np.diff(np.log(p[i0:i1 + 1])); j = D.index(dt.date(2026, 2, 2)) - i0 - 1; e = math.log(1 + J["index"]["missing_1feb"]["capw_nifty50_members"][1]); r2 = np.concatenate([r[:j], [e, r[j] - e], r[j + 1:]])
out["nifty_vol_split"] = [float(r.std(ddof=1) * 252 ** .5), float(r2.std(ddof=1) * 252 ** .5)]; print(out["nifty_vol_split"], "implied 2 Feb move", math.expm1(r[j] - e))
# 4. momentum spread with the median stock instead of the mean, and without the top 1% of holdings
R = P["ret"].copy(); brk = np.zeros(R.shape, bool)
for (t, n) in P["brk"]: R[t, n] = np.nan; brk[t, n] = True
L = np.log1p(R); me = [i for i in range(len(d) - 1) if d[i].month != d[i + 1].month and dt.date(2025, 12, 1) <= d[i] < Y1]; t1 = d.index(Y1); S = []
for a, t in enumerate(me):
    b = (me[a + 1] + 1) if a + 1 < len(me) else t1; U = liquid(P, t) & ~np.isnan(A["close"][t + 1]); h = np.prod(1 + np.nan_to_num(R[t + 2:b + 1]), axis=0) - 1; w = L[t - 251:t + 1]
    m = np.nansum(L[t - 251:t - 20], axis=0); m[((~np.isnan(w)).sum(0) < 240) | brk[t - 251:t - 20].any(0)] = np.nan; ix = np.flatnonzero(U & ~np.isnan(m)); q = np.array_split(ix[np.argsort(m[ix])], 5); ic = np.corrcoef(np.argsort(np.argsort(m[ix])), np.argsort(np.argsort(h[ix])))[0, 1]
    S.append((np.median(h[q[4]]) - np.median(h[q[0]]), ic))
S = np.array(S); out["momentum_median_version"] = dict(mean_month=float(S[:, 0].mean()), months_positive=int((S[:, 0] > 0).sum()), mean_rank_ic=float(S[:, 1].mean()), ic_positive=int((S[:, 1] > 0).sum())); print(out["momentum_median_version"])
# 5. two-year view of the liquid universe of 31 Dec 2024
t2 = d.index(dt.date(2024, 12, 31)); U = np.flatnonzero(liquid(P, t2)); bad = {n for (t, n) in P["brk"] if t > t2}; K = [n for n in U if n not in bad]; y2 = np.prod(1 + np.nan_to_num(P["ret"][t2 + 1:][:, K]), axis=0) - 1; n5 = dict(zip(*series(c, "NSE_IDX:NIFTY_500")[:2]))
out["two_years"] = dict(n=len(K), median=float(np.median(y2)), share_up=float((y2 > 0).mean()), nifty500=float(n5[Y1] / n5[d[t2]] - 1)); print(out["two_years"])
# 6. Nifty path points
for x in ("2025-12-31", "2026-01-02", "2026-03-30", "2026-10-08", "2026-11-30", "2026-12-24"): print(x, p[D.index(dt.date.fromisoformat(x))])
print("coverage", c.execute("SELECT min(obs_date),count(DISTINCT obs_date) FROM market_cap_daily").fetchone(), c.execute("SELECT min(ex_date) FROM corporate_action_sightings").fetchone())
# 7. largest one-day falls of liquid stocks that are not demergers, rights issues or other break days; stock futures available
z = [(str(P["sym"][t, n]), d[t], float(P["ret"][t, n])) for t in range(d.index(Y0) + 1, len(d)) for n in np.flatnonzero(liquid(P, t - 1) & (P["ret"][t] < -.2001)) if (t, n) not in P["brk"]]
out["largest_falls"] = sorted(z, key=lambda x: x[2]); print(out["largest_falls"])
out["stock_futures"] = dict(names=c.execute("SELECT count(DISTINCT underlying) FROM fo_bars WHERE obs_date=? AND instrument_type='STF'", [Y1]).fetchone()[0], liquid=int(liquid(P, d.index(Y1)).sum())); print(out["stock_futures"])
save("checks", out)
