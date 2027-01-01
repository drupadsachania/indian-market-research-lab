"""Development-only checks of result_dev.json: an independent SQL recomputation of the portfolio returns, what happened to
held names whose EQ bars stopped, and ties in the tree scores. Reads nothing after DEV_CUTOFF. Information only."""
import json

import h30_core as k
import duckdb
import numpy as np
from run_h30 import load_data

p, D = k.load_panel(), load_data(k.CACHE / "data_dev.npz")
res = json.load(open(k.HERE / "result_dev.json", encoding="utf-8"))
z = np.load(k.CACHE / "scores_dev.npz")
con = duckdb.connect(k.DB, read_only=True, config={"threads": 2, "memory_limit": "1GB", "temp_directory": str(k.CACHE / "duck_tmp")})
CUT = k.DEV_CUTOFF
con.execute("CREATE TEMP TABLE r AS SELECT instrument_id i, obs_date d, CASE WHEN quality='validated' THEN ret_simple ELSE 0 END x "
            "FROM returns_daily WHERE obs_date <= ? AND instrument_id LIKE 'NSE:EQ:INE%'", [CUT])
con.execute("CREATE TEMP TABLE b AS SELECT instrument_id i, obs_date d, high h, low l, close c, turnover v FROM price_bars "
            "WHERE obs_date <= ? AND instrument_id LIKE 'NSE:EQ:INE%'", [CUT])
con.execute("CREATE TEMP TABLE sym AS SELECT DISTINCT symbol, isin, series, obs_date d, instrument_id i FROM cm_bar_extras WHERE obs_date <= ?", [CUT])
day = lambda t: p.dates[t].item()
for v in ("A", "B", "C", "cmp"):
    S = {t: z[f"{v}_{t}"] for t, _ in D.form}
    cols = {t: D.FX[t][0] for t, _ in D.form}
    bt = k.backtest(p, D.form, cols, S, k.cost_cfg())
    dg, du, gone = [], [], {"moved to BE/BZ": [], "new ISIN": [], "other": []}
    prev, prevu = set(), set()
    for q, (t, t2) in enumerate(D.form):
        ids = p.ids[cols[t]]
        order = np.argsort(np.argsort(S[t], kind="stable"), kind="stable")
        top = ids[order * 5 // len(ids) == 4]
        bar = {i: (h, l) for i, h, l in con.execute("SELECT i,h,l FROM b WHERE d=?", [day(t + 1)]).fetchall()}
        held = [i for i in top if i in bar and (bar[i][0] > 1.0005 * bar[i][1] or i in prev)]
        prev = set(held)
        ret = dict(con.execute("SELECT i, product(1+x)-1 FROM r WHERE d>? AND d<=? GROUP BY 1", [day(t + 1), day(t2 + 1)]).fetchall())
        dg.append(np.mean([ret.get(i, 0.0) for i in held]) - bt["gross"][q])
        ub = [i for i in ids if i in bar and (bar[i][0] > 1.0005 * bar[i][1] or i in prevu)]
        prevu = set(ub)
        du.append(np.mean([ret.get(i, 0.0) for i in ub]) - bt["uni"][q])
        for j in bt["held"][q]:
            if np.isfinite(p.c[t2 + 1, j]):
                continue
            last = int(np.flatnonzero(np.isfinite(p.c[:t2 + 2, j]))[-1])
            isin = p.ids[j].split(":")[2]
            be = con.execute("SELECT close FROM price_bars WHERE obs_date<=? AND obs_date>? AND instrument_id IN (?,?) ORDER BY obs_date DESC LIMIT 1",
                             [day(t2 + 1), day(last), f"NSE:BE:{isin}", f"NSE:BZ:{isin}"]).fetchone()
            new = con.execute("SELECT count(*) FROM sym a JOIN sym b2 ON a.symbol=b2.symbol AND a.isin<>b2.isin WHERE a.i=? AND a.d=? AND b2.d>? AND b2.d<=?",
                              [p.ids[j], day(last), day(last), day(t2 + 1)]).fetchone()[0]
            if be:
                gone["moved to BE/BZ"].append(be[0] / p.c[last, j] - 1)
            else:
                gone["new ISIN" if new else "other"].append(0.0)
    be = gone["moved to BE/BZ"]
    print(f"{v}: SQL vs pipeline, largest monthly gap: portfolio {np.abs(dg).max():.1e}, universe {np.abs(du).max():.1e}; held names gone by the next trade: "
          + ", ".join(f"{a} {len(b)}" for a, b in gone.items())
          + (f"; raw move in BE/BZ up to the exit date: mean {np.mean(be):+.1%}, worst {min(be):+.1%}, added to mean net excess {sum(be)/74/52:+.4%} a month" if be else ""))
    if v == "B":
        print("   distinct tree scores / names per formation:", [f"{str(p.dates[t])[:7]} {len(np.unique(S[t]))}/{len(S[t])}" for t, _ in D.form][5:13:3],
              "least:", min(len(np.unique(S[t])) / len(S[t]) for t, _ in D.form))
s = {v: np.array(res["series"][v]["net_ex"]) for v in res["series"]}
for v in "ABC":
    print(f"{v} minus comparison blend, net: {k.nw(s[v]-s['cmp'])[0]:+.3%} a month, t {k.nw(s[v]-s['cmp'])[2]:+.2f}")
g, tt, mm = np.random.default_rng(0), [], []
for _ in range(40):                                                    # tied tree scores broken at random instead of by column order
    S = {}
    for t, _n in D.form:
        x = z[f"B_{t}"]
        S[t] = np.lexsort((g.random(len(x)), x)).argsort().astype(float)
    n = k.backtest(p, D.form, {t: D.FX[t][0] for t, _ in D.form}, S, k.cost_cfg())["net_ex"]
    mm.append(n.mean()); tt.append(k.nw(n)[2])
print(f"B, ties broken at random, 40 draws: net {np.mean(mm):+.3%} a month, t {min(tt):+.2f} to {max(tt):+.2f}")
