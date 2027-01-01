"""Section 4: high-low ranges, India VIX, and days at twice normal range. Weekday sessions only. Needs s3a_ranges.py output."""
from common import *
c = con(); out = {}
def mk(iid):
    d, p, h, l = series(c, iid); return {x: math.log(a / b) for x, a, b in zip(d, h, l) if x.weekday() < 5 and a > 0 and b > 0 and a >= b}
N = mk("NSE_IDX:NIFTY_50")
def grp(D, key, f=np.median):
    m = {}
    for x, v in D.items():
        if x.year >= 2016: m.setdefault(key(x), []).append(v)
    return {k: float(f(v)) for k, v in m.items()}
ym = lambda x: (x.year, x.month)
out["nifty_range_median_by_year"] = grp(N, lambda x: x.year)
M = grp(N, ym); hist = [v for k, v in M.items() if k[0] < 2026]
out["nifty_range_by_month"] = {k[1]: dict(median=v, share_of_2016_2025_months_below=float(np.mean([x < v for x in hist]))) for k, v in M.items() if k[0] == 2026}
print("NIFTY yr", {k: round(v * 100, 2) for k, v in out["nifty_range_median_by_year"].items()})
print("NIFTY mo", {k: (round(v["median"] * 100, 2), round(v["share_of_2016_2025_months_below"], 2)) for k, v in out["nifty_range_by_month"].items()})
c.execute(f"CREATE TEMP VIEW x AS SELECT * FROM read_parquet('{TMP}/rng_*.parquet')")
yr = c.execute("SELECT year(d) y, count(*), count(DISTINCT isin), median(r), avg((r>=2*norm)::int), avg((r>=3*norm)::int), avg(locked::int) FROM x GROUP BY 1 ORDER BY 1").fetchall()
out["stock_by_year"] = {r[0]: dict(stock_days=r[1], stocks=r[2], median_range=r[3], share_2x=r[4], share_3x=r[5], share_locked=r[6]) for r in yr}
for r in yr: print(r[0], r[1], r[2], f"med {r[3]:.2%} 2x {r[4]:.2%} 3x {r[5]:.2%} locked {r[6]:.2%}")
mo = c.execute("SELECT year(d),month(d), median(r), avg((r>=2*norm)::int) FROM x GROUP BY 1,2 ORDER BY 1,2").fetchall(); hm = [r[2] for r in mo if r[0] < 2026]
out["stock_by_month"] = {r[1]: dict(median_range=r[2], share_2x=r[3], share_of_2016_2025_months_below=float(np.mean([v < r[2] for v in hm]))) for r in mo if r[0] == 2026}
for k, v in out["stock_by_month"].items(): print("stock mo", k, f"{v['median_range']:.2%} 2x {v['share_2x']:.1%} pct {v['share_of_2016_2025_months_below']:.2f}")
# daily: wildest / quietest sessions for stocks
dy = c.execute("SELECT d, median(r), avg((r>=2*norm)::int), count(*) FROM x WHERE year(d)=2026 GROUP BY 1 ORDER BY 1").fetchall()
out["days_most_2x"] = [(r[0], r[2], r[1]) for r in sorted(dy, key=lambda r: -r[2])[:8]]; out["days_least_2x"] = [(r[0], r[2], r[1]) for r in sorted(dy, key=lambda r: r[2])[:5]]
print([(str(a), round(b, 3), round(m * 100, 2)) for a, b, m in out["days_most_2x"]]); print("quiet", [(str(a), round(b, 3)) for a, b, m in out["days_least_2x"]])
# 20-session stretches of the Nifty 50: mean range and realised vol
ds = [x for x in sorted(N) if Y0 < x <= Y1]; nr = np.array([N[x] for x in ds]); rm = np.convolve(nr, np.ones(20) / 20, "valid"); i, j = int(rm.argmin()), int(rm.argmax())
out["nifty_20d_stretch"] = dict(calmest=(ds[i], ds[i + 19], float(rm[i])), roughest=(ds[j], ds[j + 19], float(rm[j]))); print(out["nifty_20d_stretch"])
sm = np.array([r[1] for r in dy]); rs = np.convolve(sm, np.ones(20) / 20, "valid"); i, j = int(rs.argmin()), int(rs.argmax())
out["stock_20d_stretch"] = dict(calmest=(dy[i][0], dy[i + 19][0], float(rs[i])), roughest=(dy[j][0], dy[j + 19][0], float(rs[j]))); print(out["stock_20d_stretch"])
# India VIX
d, p, h, l = series(c, "NSE_IDX:INDIA_VIX"); V = {x: v for x, v in zip(d, p)}; y26 = {x: v for x, v in V.items() if x.year == 2026}
mm = {}
for x, v in y26.items(): mm.setdefault(x.month, []).append(v)
allv = np.array([v for x, v in V.items() if dt.date(2016, 1, 1) <= x < dt.date(2026, 1, 1)]); last = V[Y1]
hi = max(y26, key=y26.get); lo = min(y26, key=y26.get)
out["vix"] = dict(start=V[Y0], end=last, high=(hi, y26[hi]), low=(lo, y26[lo]), mean=float(np.mean(list(y26.values()))), by_month={k: dict(mean=float(np.mean(v)), min=min(v), max=max(v), last=v[-1]) for k, v in mm.items()},
    mean_by_year={y: float(np.mean([v for x, v in V.items() if x.year == y])) for y in range(2016, 2027)}, share_2016_2025_below_end=float((allv < last).mean()), sessions_above_20=int(sum(v > 20 for v in y26.values())), sessions_above_25=int(sum(v > 25 for v in y26.values())), last_above_20=max((x for x, v in y26.items() if v > 20), default=None))
print(json.dumps(out["vix"], default=clean)[:1800])
# around results: session 0 = first session on/after the board-meeting date for results
c.execute(f"""CREATE TEMP TABLE ses AS SELECT d, row_number() OVER (ORDER BY d) i FROM (SELECT DISTINCT d FROM x)""")
c.execute("""CREATE TEMP TABLE res AS SELECT DISTINCT substr(instrument_id,8) isin, symbol, meeting_date md FROM board_meetings WHERE is_results AND meeting_date BETWEEN DATE '2015-12-01' AND DATE '2026-12-24'""")
c.execute("""CREATE TEMP TABLE ev AS SELECT DISTINCT r.isin, s.i i0 FROM res r JOIN LATERAL (SELECT min(i) i FROM ses WHERE d>=r.md) s ON true""")
def around(w):
    return c.execute(f"""WITH y AS (SELECT x.*, s.i FROM x JOIN ses s USING(d) WHERE {w}),
      k AS (SELECT y.isin, y.i, min(CASE WHEN abs(y.i-e.i0)<=5 THEN y.i-e.i0 END) o, bool_or(y.i-e.i0 IN (0,1)) near FROM y JOIN ev e ON e.isin=y.isin AND y.i-e.i0 BETWEEN -5 AND 5 GROUP BY 1,2)
      SELECT coalesce(k.o::varchar,'other') o, count(*), avg((r>=2*norm)::int), avg(r/norm), median(r/norm) FROM y LEFT JOIN k USING(isin,i) GROUP BY 1 ORDER BY 1""").fetchall()
for lab, w in (("2026", "year(x.d)=2026"), ("2016_2025", "year(x.d)<2026")):
    a = around(w); z = {r[0]: r for r in a}; near = [z[k] for k in ("0", "1") if k in z]; rest = [r for r in a if r[0] not in ("0", "1")]
    f = lambda q: sum(r[1] * r[2] for r in q) / sum(r[1] for r in q)
    out["results_" + lab] = dict(by_offset={r[0]: dict(n=r[1], share_2x=r[2], mean_ratio=r[3]) for r in a}, n_near=sum(r[1] for r in near), share_near=f(near), share_rest=f(rest), share_all=f(a), near_part_of_all_2x=sum(r[1] * r[2] for r in near) / sum(r[1] * r[2] for r in a))
    print(lab, [(r[0], r[1], round(r[2], 3)) for r in a]); print({k: v for k, v in out["results_" + lab].items() if k != "by_offset"})
print("coverage: isins with >=1 result date", c.execute("SELECT count(DISTINCT isin), count(DISTINCT CASE WHEN isin IN (SELECT isin FROM res WHERE year(md)=2026) THEN isin END) FROM x WHERE year(d)=2026").fetchone())
print("result meetings/yr", c.execute("SELECT year(md),count(*),count(distinct symbol) FROM res GROUP BY 1 ORDER BY 1").fetchall())
save("roughness", out)
