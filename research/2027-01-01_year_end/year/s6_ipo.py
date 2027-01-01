"""Section 7: new listings of 2026. The stored table mixes IPOs with companies already listed on BSE, demergers and relistings.
An IPO here = NSE category 'Listed', a symbol never seen before, and a published previous close on day one that is a whole rupee amount
(for an IPO NSE prints the issue price there; for a BSE-listed company it prints the BSE close, in paise)."""
from panel import *
c = con(); out = {}
DEMERGED = {"KWIL", "VAML", "VEDPOWER", "VISL", "VOGL", "GSPLTRANS"}; NOT_IPO = {"VOEPL", "BONDADA"}   # GSPLTRANS: its own notice cites the GSPC scheme; the other two traded Rs 2-7 crore on day one, unlike any EQ-series IPO
rows = c.execute("""SELECT i.isin,i.symbol,i.segment,i.list_date,i.day1_open,i.day1_close,i.ret_1m,i.ret_3m,i.bench_1m,i.bench_3m, e.series, e.prev_close_published, b.turnover/1e7,
   (SELECT min(obs_date) FROM cm_bar_extras x WHERE x.symbol=i.symbol), (SELECT any_value(category) FROM market_cap_daily m WHERE m.symbol=i.symbol AND m.obs_date=i.list_date)
   FROM ipo_listings i JOIN cm_bar_extras e ON e.isin=i.isin AND e.obs_date=i.list_date JOIN price_bars b ON b.instrument_id=e.instrument_id AND b.obs_date=e.obs_date WHERE year(i.list_date)=2026 ORDER BY 4""").fetchall()
def kind(r):
    if r[14] == "Permitted": return "BSE-listed company admitted to trade"
    if r[2] == "SME": return "SME IPO"
    if r[13] < r[3]: return "relisting"
    if abs(r[11] - round(r[11])) < 1e-9 and r[1] not in DEMERGED | NOT_IPO: return "mainboard IPO"
    return "other new NSE listing (demerger, move from BSE)"
n500 = dict(zip(*series(c, "NSE_IDX:NIFTY_500")[:2])); cnt = {}; rec = {"mainboard IPO": [], "SME IPO": []}
for r in rows:
    k = kind(r); cnt[k] = cnt.get(k, 0) + 1
    if k not in rec: continue
    isin, sym, d0, o, cl, issue = r[0], r[1], r[3], r[4], r[5], r[11]
    b = c.execute("""SELECT e.obs_date, b.close, coalesce(rd.ca_factor,1) FROM cm_bar_extras e JOIN price_bars b USING(instrument_id,obs_date,source_id) LEFT JOIN returns_daily rd USING(instrument_id,obs_date,source_id)
        WHERE (e.isin=? OR e.symbol=?) AND e.obs_date>=? AND e.series IN ('EQ','BE','BZ','SM','ST','SZ') ORDER BY 1""", [isin, sym, d0]).fetchall()
    px = np.array([x[1] for x in b]); f = np.cumprod([x[2] for x in b]); adj = px / f      # holder's value per original share
    rec[k].append(dict(symbol=sym, listed=d0, issue=issue, open=o, close1=cl, open_vs_issue=o / issue - 1, close1_vs_issue=cl / issue - 1, now_vs_issue=adj[-1] / issue - 1, now_vs_close1=adj[-1] / cl - 1, last_date=b[-1][0], n_sessions=len(b), factor=float(f[-1]),
        ret_1m=(adj[21] / cl - 1) if len(b) > 21 else None, ret_3m=(adj[63] / cl - 1) if len(b) > 63 else None, stored_1m=r[6], stored_3m=r[7], b1=r[8], b3=r[9], n500_since=n500[Y1] / n500[d0] - 1, day1_turnover_cr=r[12], low=float(adj.min() / issue - 1)))
out["listing_rows_by_kind"] = cnt; print(cnt, len(rows))
def summ(L):
    g = lambda k: np.array([x[k] for x in L if x[k] is not None], float); s = {"n": len(L)}
    for k in ("open_vs_issue", "close1_vs_issue", "now_vs_issue", "now_vs_close1", "ret_1m", "ret_3m"):
        v = g(k); s[k] = dict(n=len(v), median=float(np.median(v)), p25=float(np.quantile(v, .25)), p75=float(np.quantile(v, .75)), share_positive=float((v > 0).mean()))
    ex = np.array([x["now_vs_close1"] - x["n500_since"] for x in L]); s["now_vs_close1_minus_n500"] = dict(median=float(np.median(ex)), share_positive=float((ex > 0).mean()))
    m = [(x["ret_1m"], x["stored_1m"]) for x in L if x["ret_1m"] is not None and x["stored_1m"] is not None]; s["check_1m_vs_stored"] = dict(n=len(m), within_0_5pp=int(sum(abs(a - b) < .005 for a, b in m)))
    s["months"] = {mm: sum(x["listed"].month == mm for x in L) for mm in range(1, 13)}; return s
for k, L in rec.items():
    s = summ(L); out[k] = s; print(k, json.dumps(s, default=clean)); o = sorted(L, key=lambda x: -x["close1_vs_issue"])
    s["best_day1"] = [(x["symbol"], x["listed"], x["issue"], x["close1_vs_issue"]) for x in o[:5]]; s["worst_day1"] = [(x["symbol"], x["listed"], x["issue"], x["close1_vs_issue"]) for x in o[::-1][:5]]
    print("  best", [(a, str(b), i, round(z, 2)) for a, b, i, z in s["best_day1"]], "\n  worst", [(a, str(b), i, round(z, 2)) for a, b, i, z in s["worst_day1"]])
    h1 = [x for x in L if x["listed"].month <= 6]; h2 = [x for x in L if x["listed"].month > 6]; s["h1"] = dict(n=len(h1), day1=float(np.median([x["close1_vs_issue"] for x in h1])), now=float(np.median([x["now_vs_issue"] for x in h1]))); s["h2"] = dict(n=len(h2), day1=float(np.median([x["close1_vs_issue"] for x in h2])), now=float(np.median([x["now_vs_issue"] for x in h2]))); print("  halves", s["h1"], s["h2"])
big = [r for r in rows if r[14] == "Listed" and r[12] >= 100 and r[2] != "SME"]; out["check_integer_rule"] = dict(day1_turnover_100cr=len(big), whole_rupee=sum(abs(r[11] - round(r[11])) < 1e-9 for r in big), not_whole=[r[1] for r in big if abs(r[11] - round(r[11])) >= 1e-9]); print(out["check_integer_rule"])
print("lowest-turnover mainboard IPOs", sorted([(round(x["day1_turnover_cr"], 1), x["symbol"]) for x in rec["mainboard IPO"]])[:8], "stopped", [(x["symbol"], str(x["last_date"])) for L in rec.values() for x in L if x["last_date"] < dt.date(2026, 12, 17)], "factors", [(x["symbol"], x["factor"]) for L in rec.values() for x in L if x["factor"] != 1])
by = c.execute("SELECT year(list_date), segment, count(*) FROM ipo_listings GROUP BY 1,2 ORDER BY 1,2").fetchall(); out["stored_rows_by_year"] = by
# earlier years with the same rule (category exists only from Feb 2024)
for y in (2024, 2025, 2026):
    z = c.execute("""SELECT i.segment, e.prev_close_published, i.day1_close, (SELECT any_value(category) FROM market_cap_daily m WHERE m.symbol=i.symbol AND m.obs_date=i.list_date), i.list_date, i.symbol, b.turnover FROM ipo_listings i JOIN cm_bar_extras e ON e.isin=i.isin AND e.obs_date=i.list_date AND e.source_id=CASE WHEN i.list_date<'2024-07-05' THEN 'nse_cm_bhavcopy_legacy' ELSE 'nse_cm_bhavcopy' END JOIN price_bars b USING(instrument_id,obs_date,source_id) WHERE year(i.list_date)=?""", [y]).fetchall()
    m = [r[2] / r[1] - 1 for r in z if r[0] != "SME" and r[3] != "Permitted" and r[1] > 0 and abs(r[1] - round(r[1])) < 1e-9 and r[5] not in DEMERGED | NOT_IPO and r[6] > 3e7]; s = [r[2] / r[1] - 1 for r in z if r[0] == "SME" and r[1] > 0]
    out.setdefault("by_year_same_rule", {})[y] = dict(mainboard=len(m), mainboard_median_day1=float(np.median(m)), sme=len(s), sme_median_day1=float(np.median(s))); print(y, out["by_year_same_rule"][y], "no category", sum(r[3] is None for r in z))
json.dump(rec, open(os.path.join(TMP, "ipo_rows.json"), "w"), default=clean)
out["rows"] = {k: [{a: x[a] for a in ("symbol", "listed", "issue", "close1", "close1_vs_issue", "now_vs_issue")} for x in L] for k, L in rec.items()}
save("ipo", out)
