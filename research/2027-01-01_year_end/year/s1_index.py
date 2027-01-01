"""Sections 1 and 2: index year, ranks, months, big days. Also the missing 1 Feb 2026 session."""
from common import *
c = con()
IDX = c.execute("""SELECT instrument_id,name,category FROM instruments WHERE category IN ('broad','sector','thematic','equal_weight')
                   AND instrument_id LIKE 'NSE_IDX:%' ORDER BY category,instrument_id""").fetchall()
def year_ret(d, p, y, cut=None):
    """Close of last session of y-1 to last session of y (or last session <= cut month/day)."""
    a = [i for i, x in enumerate(d) if x.year == y - 1]; b = [i for i, x in enumerate(d) if x.year == y and (cut is None or (x.month, x.day) <= cut)]
    if not a or not b or (d[b[0]] - d[a[-1]]).days > 10 or d[a[-1]].month != 12: return None
    return p[b[-1]] / p[a[-1]] - 1
out = {"indices": {}}
for iid, name, cat in IDX:
    d, p, h, l = series(c, iid)
    i0, i1 = d.index(Y0), d.index(Y1)
    px = p[i0:i1 + 1]; dd = d[i0:i1 + 1]; r = np.diff(np.log(px))
    rr = c.execute("""SELECT obs_date,prev_date,ret_log,quality FROM returns_daily WHERE instrument_id=? AND obs_date>? AND obs_date<=? ORDER BY 1""", [iid, Y0, Y1]).fetchall()
    chain = math.expm1(sum(x[2] for x in rr)); ok = all(x[3] == "validated" for x in rr)
    yrs = {y: year_ret(d, p, y) for y in range(2016, 2027)}; yrs = {y: v for y, v in yrs.items() if v is not None}
    yc = {y: year_ret(d, p, y, (12, 24)) for y in range(2016, 2027)}; yc = {y: v for y, v in yc.items() if v is not None}
    vols = {}
    for y in yrs:
        ix = [i for i, x in enumerate(d) if x.year == y]; vols[y] = float(np.std(np.diff(np.log(p[ix[0] - 1:ix[-1] + 1])), ddof=1) * math.sqrt(252))
    m, pk, tr = maxdd(dd, px)
    dds = {}
    for y in yrs:
        ix = [i for i, x in enumerate(d) if x.year == y]; dds[y] = maxdd(d[ix[0] - 1:ix[-1] + 1], p[ix[0] - 1:ix[-1] + 1])[0]
    j = int(p[:i1 + 1].argmax())
    out["indices"][iid[8:]] = dict(name=name, category=cat, close_2025=p[i0], close_2026=p[i1], ret=px[-1] / px[0] - 1, ret_chained=chain,
        n_ret=len(rr), all_validated=ok, vol=float(r.std(ddof=1) * math.sqrt(252)), mdd=m, mdd_peak=pk, mdd_trough=tr,
        low_close=px.min(), low_date=dd[int(px.argmin())], high_close=px.max(), high_date=dd[int(px.argmax())],
        by_year=yrs, rank=1 + sum(v > yrs[2026] for v in yrs.values()), n_years=len(yrs),
        rank_to_24dec=1 + sum(v > yc[2026] for v in yc.values()), vol_by_year=vols,
        vol_rank_high=1 + sum(v > vols[2026] for v in vols.values()), mdd_by_year=dds, mdd_rank_deep=1 + sum(v < dds[2026] for v in dds.values()),
        record_close=p[j], record_date=d[j], from_record=p[i1] / p[j] - 1, since_low=p[i1] / px.min() - 1)
print(f"{'index':24}{'ret':>8}{'chain':>8}{'vol':>7}{'mdd':>7}  peak..trough              rank  to24  volrk ddrk  from record(date)")
for k, v in sorted(out["indices"].items(), key=lambda x: -x[1]["ret"]):
    print(f"{k:24}{v['ret']:8.2%}{v['ret_chained']:8.2%}{v['vol']:7.1%}{v['mdd']:7.1%}  {v['mdd_peak']}..{v['mdd_trough']}  {v['rank']}/{v['n_years']}  {v['rank_to_24dec']}  {v['vol_rank_high']} {v['mdd_rank_deep']}  {v['from_record']:.1%} {v['record_date']} sinceLow {v['since_low']:.1%} {v['low_date']} n={v['n_ret']} ok={v['all_validated']}")
for k in ("NIFTY_50", "NIFTY_500"):
    print(k, {y: round(x * 100, 1) for y, x in out["indices"][k]["by_year"].items()}, {y: round(x * 100, 1) for y, x in out["indices"][k]["vol_by_year"].items()})
# months
def months(iid):
    d, p, _, _ = series(c, iid); res = {}; 
    last = {}
    for x, v in zip(d, p): last[(x.year, x.month)] = v
    ks = sorted(last)
    for a, b in zip(ks, ks[1:]): res[b] = last[b] / last[a] - 1
    return res
out["months"] = {}
for k in ("NIFTY_50", "NIFTY_500", "NIFTY_NEXT_50", "NIFTY_MIDCAP_150", "NIFTY_SMALLCAP_250", "NIFTY_BANK"):
    m = months("NSE_IDX:" + k)
    out["months"][k] = {f"{mm:02d}": m[(2026, mm)] for mm in range(1, 13)}
    allm = sorted(v for v in m.values())
    print(k, {mm: round(m[(2026, mm)] * 100, 2) for mm in range(1, 13)})
    if k in ("NIFTY_50", "NIFTY_500"):
        out["months"][k + "_rank_low_of_all"] = {mm: [1 + sum(v < m[(2026, mm)] for v in allm), len(allm)] for mm in range(1, 13)}
        print("   rank from worst", out["months"][k + "_rank_low_of_all"])
# days
out["days"] = {}
for k in ("NIFTY_50", "NIFTY_500"):
    d, p, _, _ = series(c, "NSE_IDX:" + k); i0, i1 = d.index(Y0), d.index(Y1)
    r = p[1:] / p[:-1] - 1; R = [(d[i + 1], float(r[i])) for i in range(i0, i1)]
    s = sorted(R, key=lambda x: -x[1]); tot = p[i1] / p[i0] - 1
    up = [x[1] for x in s]; lg = np.log1p(up)
    def without(ix): return float(np.expm1(lg.sum() - lg[ix].sum()))
    cum = np.cumsum(lg); 
    allr = np.array([(r[i]) for i in range(len(r)) if d[i + 1].year >= 2016])
    o = dict(n=len(R), up_days=sum(x > 0 for x in up), down_days=sum(x < 0 for x in up), best=s[:10], worst=s[::-1][:10], year=tot,
             without_best={n: without(slice(0, n)) for n in (1, 3, 5, 10)}, without_worst={n: without(slice(len(lg) - n, None)) for n in (1, 3, 5, 10)},
             without_both={n: float(np.expm1(lg[n:len(lg) - n].sum())) for n in (5, 10)},
             sum_best10=float(np.expm1(lg[:10].sum())), sum_worst10=float(np.expm1(lg[-10:].sum())),
             days_over_2pct={y: int(sum(abs(r[i]) >= .02 for i in range(len(r)) if d[i + 1].year == y)) for y in range(2016, 2027)},
             days_over_1pct={y: int(sum(abs(r[i]) >= .01 for i in range(len(r)) if d[i + 1].year == y)) for y in range(2016, 2027)})
    o["best_rank_since_2016"] = int((allr > s[0][1]).sum() + 1); o["worst_rank_since_2016"] = int((allr < s[-1][1]).sum() + 1)
    out["days"][k] = o; print(k, json.dumps(o, default=clean, indent=0)[:3500])
# the missing session
r = c.execute("""WITH a AS (SELECT e.instrument_id,e.symbol,e.prev_close_published pc FROM cm_bar_extras e WHERE obs_date='2026-02-02' AND series='EQ' AND isin LIKE 'INE%'),
 b AS (SELECT instrument_id,close FROM price_bars WHERE obs_date='2026-01-30')
 SELECT a.symbol, a.pc/b.close-1, (SELECT market_cap FROM market_cap_daily m WHERE m.symbol=a.symbol AND m.obs_date='2026-01-30' LIMIT 1),
  a.symbol IN (SELECT symbol FROM index_constituents WHERE index_id='NSE_IDX:NIFTY_50'), a.symbol IN (SELECT symbol FROM index_constituents WHERE index_id='NSE_IDX:NIFTY_500')
 FROM a JOIN b USING(instrument_id)""").fetchall()
rr = np.array([x[1] for x in r]); 
def w(f): 
    z = [(x[1], x[2]) for x in r if f(x) and x[2]]; return len(z), sum(a * b for a, b in z) / sum(b for _, b in z)
out["missing_1feb"] = dict(n=len(r), median=float(np.median(rr)), share_down=float((rr < 0).mean()), capw_all=w(lambda x: True), capw_nifty50_members=w(lambda x: x[3]), capw_nifty500_members=w(lambda x: x[4]))
print(out["missing_1feb"])
save("index", out)
