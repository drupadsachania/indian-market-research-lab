"""Section 5: monthly quintile spreads inside 2026. Descriptive only, before costs. Formation at the month's last session, trade at the next close."""
from panel import *
c = con(); P = load(); d = P["days"]; A = P["A"]; R = P["ret"].copy(); T, N = R.shape
for (t, n) in P["brk"]: R[t, n] = np.nan          # not market moves
L = np.log1p(R); brk = np.zeros((T, N), bool)
for (t, n) in P["brk"]: brk[t, n] = True
me = [i for i in range(T - 1) if d[i].month != d[i + 1].month and dt.date(2025, 12, 1) <= d[i] < Y1]; t1 = d.index(Y1)
n5d, n5p, _, _ = series(c, "NSE_IDX:NIFTY_500"); n5 = dict(zip(n5d, n5p))
sig = {"momentum 12-1": 1, "low volatility": -1, "low turnover (small minus large)": -1, "low market cap (small minus large)": -1}
res = {k: [] for k in sig}; rows = []
for a, t in enumerate(me):
    b = (me[a + 1] + 1) if a + 1 < len(me) else t1
    U = liquid(P, t) & ~np.isnan(A["close"][t + 1]) & ~(A["high"][t + 1] <= 1.0005 * A["low"][t + 1])
    hold = np.prod(1 + np.nan_to_num(R[t + 2:b + 1]), axis=0) - 1
    win = L[t - 251:t + 1]
    mom = np.nansum(L[t - 251:t - 20], axis=0); mom[(~np.isnan(win)).sum(0) < 240] = np.nan; mom[brk[t - 251:t - 20].any(0)] = np.nan
    vol = np.nanstd(win, axis=0); vol[(~np.isnan(win)).sum(0) < 200] = np.nan
    tv = np.nanmedian(A["turn"][t - 59:t + 1], axis=0)
    mc = dict(c.execute("SELECT symbol,max(market_cap) FROM market_cap_daily WHERE obs_date=? AND series='EQ' GROUP BY 1", [d[t]]).fetchall()); cap = np.array([mc.get(str(s), np.nan) for s in P["sym"][t]], float)
    bench = n5[d[b]] / n5[d[t + 1]] - 1; rows.append(dict(formed=d[t], bought=d[t + 1], sold=d[b], n=int(U.sum()), universe=float(hold[U].mean()), nifty500=bench, break_days=int(brk[t + 2:b + 1][:, U].sum())))
    for k, x in zip(sig, (mom, vol, tv, cap)):
        ix = np.flatnonzero(U & ~np.isnan(x)); o = ix[np.argsort(sig[k] * x[ix], kind="stable")]; q = np.array_split(o, 5)   # q[4] = the named side
        res[k].append([float(hold[j].mean()) for j in q] + [len(ix)])
out = {"periods": rows, "factors": {}}
for r in rows: print(r["formed"], r["bought"], r["sold"], r["n"], f"EW {r['universe']:.2%} N500 {r['nifty500']:.2%}", r["break_days"])
cp = lambda v: float(np.prod(1 + np.array(v)) - 1)
print("universe", cp([r["universe"] for r in rows]), "n500", cp([r["nifty500"] for r in rows])); out["universe_compounded"] = cp([r["universe"] for r in rows]); out["nifty500_compounded"] = cp([r["nifty500"] for r in rows])
for k, v in res.items():
    v = np.array(v); s = v[:, 4] - v[:, 0]
    out["factors"][k] = dict(quintile_year=[cp(v[:, i]) for i in range(5)], spread_by_month=s.tolist(), mean_month=float(s.mean()), sd_month=float(s.std(ddof=1)), t_12_months=float(s.mean() / s.std(ddof=1) * math.sqrt(len(s))), months_positive=int((s > 0).sum()),
        top_minus_universe=float(cp(v[:, 4]) - out["universe_compounded"]), worst=float(s.min()), best=float(s.max()), n_range=[int(v[:, 5].min()), int(v[:, 5].max())])
    f = out["factors"][k]; print(k, "quintiles", [round(x * 100, 1) for x in f["quintile_year"]], "months", [round(x * 100, 1) for x in s], f"mean {f['mean_month']:.2%} t {f['t_12_months']:.2f} pos {f['months_positive']}/12 n {f['n_range']}")
save("factors", out)
