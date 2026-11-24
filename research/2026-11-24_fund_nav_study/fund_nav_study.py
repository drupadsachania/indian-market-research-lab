"""Why do my fund NAVs move against "the market"? (descriptive study; no forecasts, not advice)

Usage (from the repository root):
    uv run --no-sync python research/2026-11-24_fund_nav_study/fund_nav_study.py

Data:
* AMFI NAV history (`amfi_nav_history`, raw files in storage/raw, 18 May to 23 Nov 2026). Parsed
  directly from the archived files; only the schemes below are read.
* NSE index closes (`price_bars`, nse_index_close).

For each held scheme (all Regular-Growth except DSP Overnight, Direct-Growth):
1. Timing: is a NAV dated d the result of the market close on d? Correlation of the fund's daily
   return with the matching index on the same session vs the previous session.
2. Exposure: which NSE index each fund follows most closely (R^2 of a one-index regression on daily
   returns over the sample), plus beta and R^2 against Nifty 50.
3. How often each fund moved in the opposite direction to Nifty 50 (share of sessions).
4. Last two weeks: each fund's daily change next to Nifty 50, and what a one-day-late app shows.
5. Regular vs Direct: the yearly gap between the two plans of the same scheme (the cost of the
   Regular plan's higher expense ratio, which pays distributor commission).
Writes fund_nav_study.md next to this script."""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np

from imrl import db
from imrl.config import load_settings

# AMFI scheme codes, checked 2026-11-24 against the NAVs shown in the user's app for 23 Nov.
HELD = {  # code: (short name, kind, weight in portfolio on 23 Nov from the app's current values)
    "147944": ("Bandhan Small Cap (Reg)", "equity", 0.3444),
    "148610": ("HDFC Dividend Yield (Reg)", "equity", 0.1939),
    "151751": ("HDFC Defence (Reg)", "equity", 0.0870),
    "152726": ("ICICI Pru Energy Opportunities (Reg)", "equity", 0.1312),
    "152046": ("Mahindra Manulife Business Cycle (Reg)", "equity", 0.1575),
    "101802": ("ICICI Pru Floating Interest (Reg)", "debt", 0.0840),
    "146062": ("DSP Overnight (Dir)", "debt", 0.0020),
}
DIRECT_TWIN = {"147944": "147946", "148610": "148609", "151751": "151750", "152726": "152728",
               "152046": "152045", "101802": "120425"}
WEEKS_FROM = date(2026, 11, 9)


def pct(x, d=2):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:+.{d}f}%"


def load_navs(con, settings, codes: set[str]) -> dict[str, dict[date, float]]:
    out: dict[str, dict[date, float]] = defaultdict(dict)
    for (rel,) in con.execute("SELECT local_path FROM raw_files WHERE source_id = 'amfi_nav_history'").fetchall():
        with open(settings.root / rel, encoding="latin-1") as fh:
            for line in fh:
                p = line.rstrip("\n").split(";")
                if len(p) >= 8 and p[0] in codes:
                    try:
                        out[p[0]][datetime.strptime(p[7].strip(), "%d-%b-%Y").date()] = float(p[6])
                    except ValueError:
                        continue
    return out


def main():
    s = load_settings()
    con = db.connect(s, read_only=True)
    navs = load_navs(con, s, set(HELD) | set(DIRECT_TWIN.values()))
    names = dict(con.execute("SELECT instrument_id, name FROM instruments WHERE source_id = 'nse_index_close'").fetchall())
    eq_idx = [i for (i,) in con.execute("""SELECT instrument_id FROM instruments WHERE source_id = 'nse_index_close'
                                           AND category IN ('broad', 'sector', 'thematic', 'equal_weight')""").fetchall()]
    start = min(min(v) for v in navs.values())
    closes = defaultdict(dict)
    for iid, d, c in con.execute("SELECT instrument_id, obs_date, close FROM price_bars WHERE source_id = 'nse_index_close' "
                                 "AND obs_date >= ?", [start]).fetchall():
        closes[iid][d] = c
    cal = sorted(d for d in closes["NSE_IDX:NIFTY_50"] if d.isoweekday() <= 5)   # regular sessions (Muhurat excluded)

    def rets(series: dict[date, float]) -> dict[date, float]:
        r = {}
        for a, b in zip(cal, cal[1:]):
            if a in series and b in series:
                r[b] = series[b] / series[a] - 1
        return r

    R = {c: rets(v) for c, v in navs.items()}
    I = {i: rets(closes[i]) for i in eq_idx + ["NSE_IDX:GSEC_COMPOSITE", "NSE_IDX:RATE_1D"]}
    n50 = I["NSE_IDX:NIFTY_50"]

    def paired(a, b, lag=0):
        ds = [d for d in cal if d in a]
        x, y = [], []
        for d in ds:
            k = cal.index(d) - lag
            if k >= 1 and cal[k] in b:
                x.append(a[d]); y.append(b[cal[k]])
        return np.array(x), np.array(y)

    L = ["# Why my fund NAVs moved against the market", "",
         f"Daily NAVs from AMFI ({start} to {max(max(v) for v in navs.values())}), NSE index closes. "
         "Descriptive only: what happened and why, not a forecast or a recommendation.", ""]

    # 1. timing + 2. exposure + 3. opposite days
    L += ["## 1. What each fund actually follows", "",
          "R² = share of the fund's daily moves explained by one index (1 = moves exactly with it). "
          "Same-day vs next-day correlation tests whether a NAV dated d reflects the close of d.", "",
          "| Fund | Sessions | Closest index (R²) | 2nd | Beta to Nifty 50 (R²) | Corr same day / previous day | Opposite to Nifty 50 |",
          "|---|---|---|---|---|---|---|"]
    best_idx = {}
    for code, (nm, kind, w) in HELD.items():
        f = R.get(code, {})
        fits = []
        for i in eq_idx + ["NSE_IDX:GSEC_COMPOSITE", "NSE_IDX:RATE_1D"]:
            x, y = paired(f, I[i])
            if len(x) > 40 and np.std(y) > 0 and np.std(x) > 0:
                fits.append((np.corrcoef(x, y)[0, 1] ** 2, i))
        fits.sort(reverse=True)
        best_idx[code] = fits[0][1] if fits else None
        x, y = paired(f, n50)
        beta = float(np.cov(x, y)[0, 1] / np.var(y, ddof=1)) if len(x) > 2 else float("nan")
        r2 = float(np.corrcoef(x, y)[0, 1] ** 2) if len(x) > 2 and np.std(x) > 0 else float("nan")
        bi = best_idx[code]
        c0 = np.corrcoef(*paired(f, I[bi]))[0, 1] if bi else float("nan")
        c1 = np.corrcoef(*paired(f, I[bi], lag=1))[0, 1] if bi else float("nan")
        opp = float(np.mean(np.sign(x) != np.sign(y))) if len(x) else float("nan")
        top = lambda k: f"{names.get(fits[k][1], fits[k][1])} ({fits[k][0]:.2f})" if len(fits) > k else "–"
        L.append(f"| {nm} | {len(x)} | {top(0)} | {top(1)} | {beta:.2f} ({r2:.2f}) | {c0:+.2f} / {c1:+.2f} | "
                 f"{opp:.0%} |")
    L.append("")

    # 4. last two weeks, daily
    days = [d for d in cal if d >= WEEKS_FROM]
    L += ["## 2. Day by day since 9 Nov", "",
          "Each cell = that fund's NAV change for the session (NAV dated that day). **Bold** = opposite sign to Nifty 50.", "",
          "| Session | Nifty 50 | Smallcap 250 | " + " | ".join(HELD[c][0].split(" (")[0] for c in HELD) + " | Your portfolio |",
          "|---|---|---|" + "---|" * len(HELD) + "---|"]
    port = {}
    for d in days:
        cells, tot, wsum = [], 0.0, 0.0
        for code, (nm, kind, w) in HELD.items():
            r = R.get(code, {}).get(d)
            if r is not None:
                tot += w * r; wsum += w
            txt = pct(r)
            if r is not None and d in n50 and kind == "equity" and np.sign(r) != np.sign(n50[d]):
                txt = f"**{txt}**"
            cells.append(txt)
        port[d] = tot / wsum if wsum else None
        pt = pct(port[d])
        if port[d] is not None and d in n50 and np.sign(port[d]) != np.sign(n50[d]):
            pt = f"**{pt}**"
        L.append(f"| {d:%a %d %b} | {pct(n50.get(d))} | {pct(I['NSE_IDX:NIFTY_SMALLCAP_250'].get(d))} | " + " | ".join(cells) + f" | {pt} |")
    L.append("")

    # what a one-day-late app shows
    L += ["## 3. What a one-day-late app shows", "",
          "Most apps show the latest NAV the next morning, so during session d you see the change of session d-1. "
          "Opposite-sign days between the portfolio and Nifty 50:", ""]
    same = sum(1 for d in days if port.get(d) is not None and d in n50 and np.sign(port[d]) != np.sign(n50[d]))
    lagged = 0
    rows = []
    for a, b in zip(days, days[1:]):
        if port.get(a) is not None and b in n50:
            opp = np.sign(port[a]) != np.sign(n50[b])
            lagged += opp
            rows.append(f"| {b:%a %d %b} | {pct(n50[b])} | {pct(port[a])} (NAV of {a:%d %b}) | {'opposite' if opp else 'same'} |")
    L += [f"* Same-day comparison: opposite on **{same} of {len(days)}** sessions.",
          f"* As seen in a one-day-late app: opposite on **{lagged} of {len(days) - 1}** sessions.", "",
          "| Day you look | Nifty 50 that day | What the app shows | |", "|---|---|---|---|"] + rows + [""]

    # 5. regular vs direct
    L += ["## 4. Regular vs Direct plan of the same scheme", "",
          "Same portfolio, different expense ratio. The gap below is the yearly return given up by the Regular plan "
          "over this sample (it funds the distributor's commission).", "",
          "| Scheme | Regular growth | Direct growth | Gap per year |", "|---|---|---|---|"]
    for reg, dirc in DIRECT_TWIN.items():
        a, b = navs.get(reg, {}), navs.get(dirc, {})
        common = sorted(set(a) & set(b))
        if len(common) < 20:
            continue
        d0, d1 = common[0], common[-1]
        yrs = (d1 - d0).days / 365.25
        gr = (a[d1] / a[d0]) ** (1 / yrs) - 1
        gd = (b[d1] / b[d0]) ** (1 / yrs) - 1
        L.append(f"| {HELD[reg][0].replace(' (Reg)', '')} | {pct(gr)} | {pct(gd)} | {pct(gd - gr)} |")
    L += ["", "Annualised from about six months; the gap is steady (it is a fee), the returns themselves are not.", ""]

    out = Path(__file__).with_name("fund_nav_study.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
