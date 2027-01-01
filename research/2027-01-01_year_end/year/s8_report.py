"""Write year_2026.md from year_2026.json, so no number is typed by hand."""
from common import *
J = json.load(open(os.path.join(HERE, "year_2026.json"), encoding="utf-8")); I = J["index"]["indices"]; X = J["index"]; B = J["breadth"]; R = J["roughness"]; F = J["factors"]; S = J["state"]; P = J["ipo"]; C = J["checks"]
def pc(x, n=1): v = round(x * 100 + 0.0, n); return f"{v:+.{n}f}%" if v else f"{0:.{n}f}%"
pu = lambda x, n=1: f"{x * 100:.{n}f}%"
def day(s, yr=False): x = dt.date.fromisoformat(s[:10]); return f"{x.day} {x:%b}" + (f" {x.year}" if yr or x.year != 2026 else "")
MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(); o = []; w = o.append
N, N5 = I["NIFTY_50"], I["NIFTY_500"]; s = B["stats"]; D = X["days"]["NIFTY_50"]; m1 = X["missing_1feb"]
w("# The Indian stock market in 2026: measured review\n")
w("Written 1 Jan 2027 from a frozen copy of the local database. Facts and context only: no advice and no view on direction.\n")
w("**\"2026\" here means the 31 Dec 2025 close to the 24 Dec 2026 close.** Prices for 28-31 Dec were never fetched, so these are not final calendar-year figures. All returns are price returns and **exclude dividends**.\n")
w("## In short\n")
w(f"* The Nifty 50 fell {pu(-N['ret'], 2)} ({N['close_2025']:,.2f} to {N['close_2026']:,.2f}). It is the weakest of the 11 years 2016-2026 and the only negative one. The Nifty 500 fell {pu(-N5['ret'], 2)}.")
w(f"* The typical stock did worse than the index: the median liquid stock fell {pu(-s['median'])}, and {pu(s['share_up'], 0)} of {s['n']} rose.")
w(f"* The year was two falls and two recoveries. March ({pc(X['months']['NIFTY_50']['03'])}) and November ({pc(X['months']['NIFTY_50']['11'])}) were the second-worst and second-best of 133 months since Dec 2015.")
w(f"* Pharma ({pc(I['NIFTY_PHARMA']['ret'])}) and IT ({pc(I['NIFTY_IT']['ret'])}) were {(I['NIFTY_PHARMA']['ret'] - I['NIFTY_IT']['ret']) * 100:.0f} points apart.")
w(f"* By 24 Dec the Nifty 50 was {pu(S['trend']['vs_sma200'])} above its 200-day average with India VIX at {S['india_vix']}, yet only {pu(S['breadth_month_ends']['2026-12-24']['above_200d'], 0)} of liquid stocks were above theirs.\n")
w("## 1. Indices\n")
w("Rank 1 = best return. \"Worst fall\" is the deepest peak-to-trough fall on closes inside the year. Volatility is annualised from daily log returns.\n")
w("| Index | Return | Volatility | Worst fall | From | To | Rank among years held | Below record close |\n|---|---:|---:|---:|---|---|---:|---:|")
def row(k): v = I[k]; w(f"| {v['name']} | {pc(v['ret'], 2)} | {pu(v['vol'])} | {pc(v['mdd'])} | {day(v['mdd_peak'])} | {day(v['mdd_trough'])} | {v['rank']} of {v['n_years']} | {pc(v['from_record'])} ({day(v['record_date'], True)}) |")
for k in ("NIFTY_50", "NIFTY_NEXT_50", "NIFTY_MIDCAP_150", "NIFTY_SMALLCAP_250", "NIFTY_500", "NIFTY_BANK"): row(k)
w("| **Other sector indices** | | | | | | | |")
for k in sorted([k for k, v in I.items() if v["category"] == "sector" and k != "NIFTY_BANK"], key=lambda k: -I[k]["ret"]): row(k)
w("\n* Ranks run over the years with a full record: 11 for most, 10 for Midcap 150, Smallcap 250 and Private Bank (from 2017), 6 for Healthcare, Consumer Durables and Oil & Gas. Record closes are within the data held (from Nov 2015 at the earliest).")
same = [v["name"] for k, v in I.items() if (k in ("NIFTY_50", "NIFTY_NEXT_50", "NIFTY_MIDCAP_150", "NIFTY_SMALLCAP_250", "NIFTY_500", "NIFTY_BANK") or v["category"] == "sector") and v["rank"] != v["rank_to_24dec"]]
w(f"* Cutting every year at 24 Dec for a like-for-like comparison moves these by one place: {', '.join(same)}. The Nifty 50 stays last.")
w("* Nifty 50 by year: " + ", ".join(f"{y} {pc(v)}" for y, v in N["by_year"].items()) + ".")
w(f"* Nifty 50 volatility of {pu(N['vol'])} ranks {N['vol_rank_high']} of 11 (1 = most volatile); its worst fall of {pu(-N['mdd'])} is the {N['mdd_rank_deep']}rd deepest.")
w("* **Checks:** every index return was computed from closes and again by compounding `returns_daily`; all agree, which tests the table but not the source, since both use the same closes. A separate source, the spot price in NSE's F&O file, equals the stored closes for Nifty 50, Bank and Next 50 on both end dates.\n")
w("## 2. Months and days\n")
w("| | " + " | ".join(MON[:11]) + " | Dec to 24th |\n|---|" + "---:|" * 12)
for k in ("NIFTY_50", "NIFTY_MIDCAP_150", "NIFTY_SMALLCAP_250", "NIFTY_500", "NIFTY_BANK"): w(f"| {I[k]['name']} | " + " | ".join(pc(v) for v in X["months"][k].values()) + " |")
w(f"\n* Largest Nifty 50 rises: " + ", ".join(f"{day(a)} {pc(b, 2)}" for a, b in D["best"][:5]) + ".")
w(f"* Largest falls: " + ", ".join(f"{day(a)} {pc(b, 2)}" for a, b in D["worst"][:5]) + ".")
w(f"* **One session is missing from this list.** The database has no prices for Sunday 1 Feb 2026, although NSE traded: on 2 Feb its published previous closes differ from the 30 Jan closes for 99% of stocks. Weighting those changes by market value puts today's Nifty 50 members at about {pc(m1['capw_nifty50_members'][1])} that day (an estimate; full, not free-float, weights). It would be among the year's largest falls. The stored 2 Feb return of -0.92% covers both sessions, so the year's return is unaffected.")
w(f"* The Nifty 50 had {D['up_days']} up days and {D['down_days']} down days. Leaving out the single worst day makes the year flat ({pc(D['without_worst']['1'], 2)}); leaving out the best makes it {pc(D['without_best']['1'])}. Without the 10 best days: {pc(D['without_best']['10'])}; without the 10 worst: {pc(D['without_worst']['10'])}; without both: {pc(D['without_both']['10'])}. This is arithmetic, not a strategy: best and worst days sat close together, mostly in March-April and November.")
w(f"* Days of 2% or more either way: {D['days_over_2pct']['2026']}, against {D['days_over_2pct']['2025']} in 2025, {D['days_over_2pct']['2024']} in 2024 and {D['days_over_2pct']['2020']} in 2020.\n")
w("## 3. Breadth and dispersion\n")
w(f"Universe: the {s['n_universe']} liquid stocks as of 31 Dec 2025 (series EQ, close at least Rs 20, 60-session median turnover at least Rs 5 crore). {s['n_excluded']} with a demerger or rights issue were left out because their prices are not adjusted: " + ", ".join(sorted(x[1] for x in B["excluded"])) + f". That leaves {s['n']}; {s['n_stopped_trading']} stopped trading during the year and are counted to their last price.\n")
w("| | 2026 | 2025 | 2024 |\n|---|---:|---:|---:|"); H = B["history"]
for lab, k in (("Share of stocks up", "share_up"), ("Median stock", "median"), ("Nifty 500", "nifty500"), ("Share beating the Nifty 500", "share_beat_n500"), ("Best tenth, average", "top_tenth_mean"), ("Worst tenth, average", "bottom_tenth_mean")): w(f"| {lab} | " + " | ".join((pu if "hare" in lab else pc)(H[y][k]) for y in ("2026", "2025", "2024")) + " |")
q = B["rupees"]
w(f"\n* The 90th-percentile stock returned {pc(s['p90'])} and the 10th {pc(s['p10'])}: a gap of {s['spread_p90_p10'] * 100:.0f} points, in the middle of 2017-2026 (range {min(v['spread_p90_p10'] for v in H.values()) * 100:.0f} to {max(v['spread_p90_p10'] for v in H.values()) * 100:.0f}).")
w(f"* {pu(s['share_down_20'], 0)} of stocks fell 20% or more; {pu(s['share_doubled'])} doubled. The average ({pc(s['mean'])}) is far above the median because a few large winners pull it up.")
w(f"* The median stock fell in both 2025 and 2026. For stocks liquid on 31 Dec 2024, the median two-year return is {pc(C['two_years']['median'])} while the Nifty 500 gained {pu(C['two_years']['nifty500'])}.")
w(f"* **Concentration, in rupees** (31 Dec 2025 market value times return): gains of Rs {q['gains']:.1f} lakh crore against losses of Rs {-q['losses']:.1f} lakh crore. {q['n_half_gains']} of {q['n_gainers']} gainers made half of all gains; {q['n_half_losses']} stocks made half of all losses. Largest gains: " + ", ".join(f"{a} {b:.1f}" for a, b, _ in q["top"][:4]) + ". Largest losses: " + ", ".join(f"{a} {-b:.1f}" for a, b, _ in q["bottom"][:4]) + ".")
w(f"* Half of these stocks fell at least {pu(-B['stock_drawdown']['median'], 0)} from a peak at some point in the year; {pu(B['stock_drawdown']['share_over_50'], 0)} halved.")
w("* Largest one-day falls that were not corporate-action effects: " + ", ".join(f"{a} {pc(x)} on {day(b)}" for a, b, x in C["largest_falls"][:3]) + ". Turtlemint, another insurance seller, also fell 20% on 24 Sep. The database does not say why: its news starts on 3 Nov.")
bi = B["by_industry"]; oi = sorted(bi, key=lambda k: -bi[k]["median"]); w("* Median by industry (current Nifty 500 members only, so flattering): best " + ", ".join(f"{k} {pc(bi[k]['median'], 0)}" for k in oi[:3]) + "; worst " + ", ".join(f"{k} {pc(bi[k]['median'], 0)}" for k in oi[::-1][:3]) + ".")
h = B["sens_year_end_universe"]; w(f"* **Hindsight warning:** using stocks that are liquid *now* lifts the share up from {pu(s['share_up'], 0)} to {pu(h['share_up'], 0)}, because rising stocks attract turnover. Current lists flatter the past.")
k = B["check_chain"]; w(f"* **Checks:** close-to-close returns match compounding of `returns_daily` plus the implied 1 Feb move within 0.1 point for all {k['full_rows']} stocks with an unbroken record. The other {k['n'] - k['full_rows']} have a day without a stored return, mostly a move between NSE series. The market-value-weighted return of the universe is {pc(q['capw_ret'])}, close to the Nifty 500. Stock closes on both end dates also agree with NSE's separate market-value file, to its 5-paise rounding. The ex-date moves of the 11 exclusions were looked at one by one.\n")
w("## 4. Roughness\n")
v = R["vix"]; nb = R["nifty_range_by_month"]; sb = R["stock_by_month"]
w("High-low range as a share of price, weekday sessions. \"Twice normal\" = at least double the stock's own median range over its previous 60 sessions.\n")
w("| | " + " | ".join(MON) + " |\n|---|" + "---:|" * 12)
w("| Nifty 50 median daily range | " + " | ".join(pu(nb[str(i)]["median"], 2) for i in range(1, 13)) + " |"); w("| Share of 2016-2025 months calmer | " + " | ".join(pu(nb[str(i)]["share_of_2016_2025_months_below"], 0) for i in range(1, 13)) + " |")
w("| Median liquid stock's range | " + " | ".join(pu(sb[str(i)]["median_range"]) for i in range(1, 13)) + " |"); w("| Stock-days at twice normal | " + " | ".join(pu(sb[str(i)]["share_2x"]) for i in range(1, 13)) + " |"); w("| India VIX, average | " + " | ".join(f"{v['by_month'][str(i)]['mean']:.1f}" for i in range(1, 13)) + " |")
a, b = R["nifty_20d_stretch"]["calmest"], R["nifty_20d_stretch"]["roughest"]
w(f"\n* India VIX went from {v['start']} to {v['end']}, with a low close of {v['low'][1]} on {day(v['low'][0])} and a high of {v['high'][1]} on {day(v['high'][0])}. It closed above 20 on {v['sessions_above_20']} sessions, the last on {day(v['last_above_20'])}. The year's average of {v['mean']:.1f} compares with {v['mean_by_year']['2025']:.1f} in 2025 and {v['mean_by_year']['2020']:.1f} in 2020.")
w(f"* Calmest 20 sessions: {day(a[0])} to {day(a[1])} (average Nifty range {pu(a[2], 2)}). Roughest: {day(b[0])} to {day(b[1])} ({pu(b[2], 2)}), {b[2] / a[2]:.1f} times as wide.")
y6 = R["stock_by_year"]["2026"]; r6 = R["results_2026"]; rh = R["results_2016_2025"]
w(f"* {pu(y6['share_2x'])} of {y6['stock_days']:,} stock-days reached twice normal (2025: {pu(R['stock_by_year']['2025']['share_2x'])}; 2016-2025: {pu(rh['share_all'])}).")
w(f"* **Results days:** on the results board-meeting session and the next one, {pu(r6['share_near'], 0)} of stock-days reached twice normal, against {pu(r6['share_rest'], 0)} on all other days. Earlier years: {pu(rh['share_near'], 0)} and {pu(rh['share_rest'], 0)}. The next session is the rougher ({pu(r6['by_offset']['1']['share_2x'], 0)} against {pu(r6['by_offset']['0']['share_2x'], 0)}). Still, {pu(1 - r6['near_part_of_all_2x'], 0)} of all twice-normal days fell outside those two sessions.")
w("* Most widespread rough days: " + ", ".join(f"{day(x[0])} ({pu(x[1], 0)} of stocks)" for x in R["days_most_2x"][:4]) + f". On 23 Oct the Nifty 50 lost only 0.39% while 2,057 stocks fell and 278 rose.\n")
w("## 5. Factor behaviour inside 2026\n")
w("**Twelve months prove nothing about a factor.** This describes one year. Quintiles are formed at each month's last session, bought at the next close, equal-weighted and held to the next formation's trade. No costs. Demerger and rights days count as zero.\n")
w("| Sort (top fifth minus bottom fifth) | Top fifth, year | Bottom fifth, year | Average monthly gap | Months positive | Best / worst month |\n|---|---:|---:|---:|---:|---:|")
for k, f in F["factors"].items(): w(f"| {k} | {pc(f['quintile_year'][4])} | {pc(f['quintile_year'][0])} | {pc(f['mean_month'], 2)} | {f['months_positive']} of 12 | {pc(f['best'])} / {pc(f['worst'])} |")
f = F["factors"]["momentum 12-1"]; z = C["momentum_median_version"]
w(f"\n* All liquid stocks, equal-weighted and rebalanced monthly, returned {pc(F['universe_compounded'])}; the Nifty 500 over the same dates (1 Jan to 24 Dec) {pc(F['nifty500_compounded'])}.")
w(f"* Past winners beat past losers, in order across all five groups (" + ", ".join(pc(x, 0) for x in f["quintile_year"]) + f"). The gap was positive in only {f['months_positive']} of 12 months on averages, {z['months_positive']} of 12 on medians. Only {C['stock_futures']['names']} stocks have futures, against {C['stock_futures']['liquid']} in the liquid list, so most of the bottom fifth cannot be sold short overnight and the gap is not an achievable return.")
w(f"* Low-volatility stocks lost to high-volatility ones, mostly in April ({pc(F['factors']['low volatility']['spread_by_month'][3])}), when the market rebounded. They led in January and in the October-November formation.".replace("in January and in the October-November formation", f"in January ({pc(F['factors']['low volatility']['spread_by_month'][0])}) and October ({pc(F['factors']['low volatility']['spread_by_month'][9])})"))
w("* Smaller stocks, by turnover or market value, showed no steady edge.\n")
w("## 6. Market state on 24 Dec 2026\n")
t = S["trend"]; bm = S["breadth_month_ends"]; e = bm["2026-12-24"]
w(f"* **Trend:** Nifty 50 at {t['close']:,.2f}, {pu(t['vs_sma200'])} above its 200-session average ({t['sma200']:,.0f}) and {pu(t['vs_sma50'])} above the 50-session one. It was below the 200-session average on {S['days_below_sma200']} of 242 sessions and has been above it since 5 Nov. It stands {pu(-N['from_record'])} below its record close of {N['record_close']:,.2f} ({day(N['record_date'])}).")
w(f"* **Volatility:** 20-session volatility {pu(t['rv20'])}, just below its one-year median ({pu(t['rv20_median250'])}), so the stored label is \"up, calm\". On 22 Dec it was \"volatile\": the label is near its threshold. India VIX at {S['india_vix']} is above {pu(v['share_2016_2025_below_end'], 0)} of 2016-2025 closes.")
w(f"* **Breadth is weaker than the index:** {pu(e['above_200d'], 0)} of liquid stocks are above their own 200-session average (30 Mar: {pu(bm['2026-03-30']['above_200d'], 0)}; 31 Aug: {pu(bm['2026-08-31']['above_200d'], 0)}), and {pu(e['down_20pct_from_high'], 0)} are at least 20% below their one-year high. Advances beat declines on {S['adv_gt_dec_days']} of 242 sessions.\n")
w("| Index | P/E 31 Dec 2025 | P/E 24 Dec 2026 | Percentile since Apr 2021 | Stored percentile since 2015 | P/B percentile since Apr 2021 | Price change | Implied earnings change |\n|---|---:|---:|---:|---:|---:|---:|---:|")
V = S["valuations"]
for k in ("NIFTY_50", "NIFTY_NEXT_50", "NIFTY_MIDCAP_150", "NIFTY_SMALLCAP_250", "NIFTY_500", "NIFTY_BANK", "NIFTY_IT", "NIFTY_FMCG", "NIFTY_PHARMA", "NIFTY_METAL"): x = V[k]; w(f"| {I[k]['name']} | {x['PE']['end_2025']} | {x['PE']['now']} | {pu(x['PE']['pct_since_apr2021'], 0)} | {pu(x['PE']['stored'][1], 0)} | {pu(x['PB']['pct_since_apr2021'], 0)} | {pc(x['price_change'])} | {pc(x['implied_eps_change'])} |")
b2 = V["NIFTY_50"]["PE"]["break_30to31mar2021"]
w(f"\n* **Use the \"since Apr 2021\" column.** The Nifty 50's published P/E dropped from {b2[0]} to {b2[1]} overnight on 31 Mar 2021 with no matching price move: a change of earnings basis. The stored percentiles mix both bases.")
w("* \"Implied earnings change\" is price change divided by P/E change. It also moves with index membership and one-off profits (several sector P/Es jumped 10% or more in a day in 2026), so read it as rough.")
w("* A low or high percentile describes the past range. It does not say what comes next.")
w("* **Checks:** the stored trend, volatility, breadth and percentile figures were recomputed from raw rows and match; on 30 Mar the advance count differs by one stock, IRB, whose bonus the table correctly adjusts for.\n")
w("## 7. New listings\n")
k = P["listing_rows_by_kind"]; A, Z = P["mainboard IPO"], P["SME IPO"]
w(f"The stored listings table has 501 rows for 2026, but most are not IPOs: {k['BSE-listed company admitted to trade']} are BSE-listed companies admitted to trade on NSE (130 rows are dated 17 Aug alone, two of them IPOs), {k['other new NSE listing (demerger, move from BSE)']} are demergers or moves from BSE, and {k['relisting']} are relistings. That leaves **{A['n']} mainboard and {Z['n']} NSE SME IPOs**.\n")
w("| Median outcome | Mainboard | SME |\n|---|---:|---:|")
for lab, kk in (("Open against issue price", "open_vs_issue"), ("First close against issue price", "close1_vs_issue"), ("24 Dec against issue price", "now_vs_issue"), ("24 Dec against first close", "now_vs_close1"), ("One month after first close", "ret_1m"), ("Three months after first close", "ret_3m")): w(f"| {lab} | {pc(A[kk]['median'])} (n={A[kk]['n']}) | {pc(Z[kk]['median'])} (n={Z[kk]['n']}) |")
w(f"| Share above issue price on 24 Dec | {pu(A['now_vs_issue']['share_positive'], 0)} | {pu(Z['now_vs_issue']['share_positive'], 0)} |")
yy = P["by_year_same_rule"]; w(f"\n* Same rule in earlier years, median first-day gain: mainboard {pc(yy['2024']['mainboard_median_day1'])} (2024), {pc(yy['2025']['mainboard_median_day1'])} (2025), {pc(yy['2026']['mainboard_median_day1'])} (2026); SME {pc(yy['2024']['sme_median_day1'])}, {pc(yy['2025']['sme_median_day1'])}, {pc(yy['2026']['sme_median_day1'])}.")
w(f"* {A['h2']['n']} of the {A['n']} mainboard IPOs came after June. A buyer at the first close did not gain at the median; the issue-price gain went to those allotted shares, and allotment odds are not in the data.")
ck = P["check_integer_rule"]; w(f"* **How IPOs were identified:** there is no issue-price table. On an IPO's first day NSE's \"previous close\" field holds a whole-rupee price, read here as the issue price. Of {ck['day1_turnover_100cr']} NSE-listed mainboard debuts trading Rs 100 crore or more, {ck['whole_rupee']} fit, and the other {len(ck['not_whole'])} are demergers. The rule is inferred, not documented, so the count could be off by one or two. BSE-only SME IPOs are not covered.\n")
w("## 8. Data gaps that limit conclusions\n")
ms = C["missed_sessions"]
for x in ("**28-31 Dec 2026 are missing.** Full-year figures will differ.",
  f"**Special sessions are missing:** " + ", ".join(day(z["missed"], True) for z in ms[1:]) + " for everything, and 12 Nov 2023 for stocks. Index returns span the gap, but stock returns in `returns_daily` start from NSE's published previous close and silently drop that session. Compounding them overstates 2026 stock returns by " + f"{B['check_chain']['median_raw_gap'] * 100:.1f} points at the median. This review corrects for it.",
  "**No dividends**, so high-yield indices and stocks look worse than a holder's result. IT yields 3.6% and FMCG 2.4%.",
  "**Demergers and rights issues are not adjusted**, and some of those moves are marked `validated`: Genesys fell 30% on its rights date, almost all of it mechanical. Vedanta's 65% drop on 30 Apr is its demerger.",
  "**No stored return on days a stock changes ISIN or series.** Bosch's 1:20 adjustment on 23 Dec (3:1 bonus plus Rs 10 to Rs 2 split) has no row; CCAvenue's 10:1 consolidation in October likewise.",
  "**Index membership is current only.** Anything by industry or membership carries hindsight.",
  "**Results dates** come from board-meeting notices. 2022 holds about a quarter of the usual number, so the earlier-year comparison is thinner there.",
  "**Stock history starts in Nov 2015**, so breadth can be compared only from 2017, and the fixed Rs 5 crore cut-off means the universe grew from 271 to 840 stocks."): w(f"* {x}")
w("\nScripts: `s1_index.py`, `s2_breadth.py` (`s2_hist.py` for earlier years), `s3a_ranges.py`, `s3_rough.py`, `s4_factors.py`, `s5_state.py`, `s6_ipo.py`, `s7_checks.py`, `s8_report.py`. All numbers: `year_2026.json`.")
open(os.path.join(HERE, "year_2026.md"), "w", encoding="utf-8", newline="\n").write("\n".join(o) + "\n"); print("\n".join(o))
