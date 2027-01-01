"""Stock panel (main board EQ/BE/BZ, ISIN INE*): entities survive ISIN changes (splits) and renames. Cached in the scratchpad.
`ret` is close-to-close with the bonus/split factor, so it spans sessions the database missed (e.g. 1 Feb 2026) and trading gaps.
`brk` marks days whose move is not a market move: demerger, capital reduction, rights ex-dates, flagged or unexplained ISIN changes."""
import sys, pickle, warnings
from common import *
warnings.simplefilter("ignore")
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python"))
from imrl.market.returns import ca_factors   # the text parser returns-v2 uses
def cache(tag): return os.path.join(TMP, f"year_panel_{tag}.pkl")
def build(tag, start, end):
    c = con()
    rows = c.execute("""SELECT e.instrument_id, e.symbol, e.isin, e.series, e.obs_date, b.open, b.high, b.low, b.close, b.turnover, e.prev_close_published,
        r.ret_simple, r.ca_factor, r.quality
        FROM cm_bar_extras e JOIN price_bars b USING(instrument_id,obs_date,source_id)
        LEFT JOIN returns_daily r USING(instrument_id,obs_date,source_id)
        WHERE e.obs_date BETWEEN ? AND ? AND (e.source_id='nse_cm_bhavcopy' OR e.obs_date<DATE '2024-07-05')
          AND e.isin LIKE 'INE%' AND e.series IN ('EQ','BE','BZ') AND b.close>0 ORDER BY e.obs_date""", [start, end]).fetchall()
    par = {}
    def f(x):
        par.setdefault(x, x)
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for r in rows:
        a, b = f("S" + r[1]), f("I" + r[2])
        if a != b: par[b] = a
    fac, brk_ca = {}, {}
    for s, x, p, k in c.execute("SELECT DISTINCT symbol, ex_date, upper(purpose), kind FROM corporate_action_sightings WHERE ex_date BETWEEN ? AND ?", [start, end]).fetchall():
        if k in ("bonus", "split"):
            for kk, v in ca_factors(p).items(): fac.setdefault(s, {}).setdefault(x, {})[kk] = v
        if any(w in p for w in ("DEMERG", "SCHEME", "ARRANG", "SPIN", "CAPITAL RED", "REDUCTION")): brk_ca.setdefault(s, {})[x] = p
        elif "RIGHT" in p and "BUY" not in p: brk_ca.setdefault(s, {})[x] = p
    days = sorted({r[4] for r in rows}); di = {d: i for i, d in enumerate(days)}
    ents = sorted({f("I" + r[2]) for r in rows}); ei = {e: i for i, e in enumerate(ents)}
    T, N = len(days), len(ents)
    A = {k: np.full((T, N), np.nan) for k in ("open", "high", "low", "close", "turn", "pc", "rs", "fac", "flag")}
    ser = np.full((T, N), "", dtype="U2"); sym = np.full((T, N), "", dtype="U20"); iid = np.full((T, N), "", dtype="U12"); dup = 0
    for r in rows:
        t, n = di[r[4]], ei[f("I" + r[2])]
        if ser[t, n] != "":
            dup += 1
            if (r[9] or 0) < (A["turn"][t, n] or 0): continue
        for k, v in zip(("open", "high", "low", "close", "turn", "pc", "rs", "fac"), (*r[5:12], r[12])): A[k][t, n] = np.nan if v is None else v
        A["flag"][t, n] = r[13] == "flagged"; ser[t, n], sym[t, n], iid[t, n] = r[3], r[1], r[2]
    ret = np.full((T, N), np.nan); newisin = []; brk = {}
    for n in range(N):
        tt = np.flatnonzero(ser[:, n] != ""); syms = set(sym[tt, n])
        bc = {x: p for s in syms for x, p in brk_ca.get(s, {}).items()}
        for a, b in zip(tt, tt[1:]):
            raw = A["close"][b, n] / A["close"][a, n]; g = A["fac"][b, n]; g = 1.0 if np.isnan(g) else g
            if np.isnan(A["rs"][b, n]) and g == 1.0:       # no stored return: gap, series or ISIN change -> look for a factor in between
                h = 1.0
                for s in syms:
                    for x, q in fac.get(s, {}).items():
                        if days[a] < x <= days[b]: h = float(np.prod(list(q.values())))
                if h != 1.0 and abs(math.log(raw / h)) < abs(math.log(raw)): g = h
            r = raw / g - 1; ret[b, n] = r; why = None
            if iid[a, n] != iid[b, n]:
                newisin.append((days[b], str(sym[b, n]), raw, g, r))
                if abs(math.log1p(r)) > .35: why = "ISIN change, unexplained jump"
            if A["flag"][b, n]: why = "flagged in returns_daily"
            for x, p in bc.items():
                if days[a] < x <= days[b]: why = p
            if why: brk[(b, n)] = (days[b], str(sym[b, n]), why, r)
    out = dict(days=days, A=A, ser=ser, sym=sym, iid=iid, ret=ret, newisin=newisin, dup=dup, brk=brk)
    pickle.dump(out, open(cache(tag), "wb"), 4); return out
def load(tag="2026", start=dt.date(2024, 7, 8), end=Y1):
    return pickle.load(open(cache(tag), "rb")) if os.path.exists(cache(tag)) else build(tag, start, end)
def liquid(P, t):
    """Series EQ, close >= 20, 60-session median turnover >= Rs 5 crore with >= 50 sessions present."""
    w = P["A"]["turn"][max(0, t - 59):t + 1]; n = (~np.isnan(w)).sum(0)
    return (P["ser"][t] == "EQ") & (P["A"]["close"][t] >= 20) & (np.nanmedian(w, axis=0) >= 5e7) & (n >= 50)
def year_stats(P, y, bench):
    """Year return of every stock in the liquid universe at the last session of y-1. Stocks with a break day are left out."""
    d = P["days"]; t0 = max(i for i, x in enumerate(d) if x.year == y - 1); t1 = max(i for i, x in enumerate(d) if x.year == y)
    U = np.flatnonzero(liquid(P, t0)); bad = {n: v for (t, n), v in P["brk"].items() if t0 < t <= t1}
    keep = np.array([n for n in U if n not in bad]); R = np.nan_to_num(P["ret"][t0 + 1:t1 + 1][:, keep]); yr = np.prod(1 + R, axis=0) - 1
    last = np.array([np.flatnonzero(P["ser"][:t1 + 1, n] != "").max() for n in keep])
    s = np.sort(yr); k = len(s) // 10
    return dict(y=y, t0=t0, t1=t1, keep=keep, yr=yr, stopped=keep[last < t1 - 5], U=U, excluded=[bad[n] for n in U if n in bad],
        stats=dict(n_universe=len(U), n_excluded=int(sum(n in bad for n in U)), n=len(keep), n_stopped_trading=int((last < t1 - 5).sum()),
            share_up=float((yr > 0).mean()), median=float(np.median(yr)), mean=float(yr.mean()), nifty500=bench, share_beat_n500=float((yr > bench).mean()),
            p10=float(np.quantile(yr, .1)), p25=float(np.quantile(yr, .25)), p75=float(np.quantile(yr, .75)), p90=float(np.quantile(yr, .9)),
            top_tenth_mean=float(s[-k:].mean()), bottom_tenth_mean=float(s[:k].mean()), spread_p90_p10=float(np.quantile(yr, .9) - np.quantile(yr, .1)),
            share_down_20=float((yr <= -.2).mean()), share_down_50=float((yr <= -.5).mean()), share_up_50=float((yr >= .5).mean()), share_doubled=float((yr >= 1).mean())))
