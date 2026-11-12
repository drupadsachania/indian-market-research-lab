"""Muhurat-session study (2026-11-08). Reproducible: reads only archived raw NSE files.

Question: how did major NSE indices move in past Diwali Muhurat sessions, measured from the
previous regular session's close to the Muhurat close?

Run:  uv run python research/2026-11-08_muhurat/study.py
Dates: past Muhurat dates are candidates from memory, VERIFIED here by (a) NSE having published
an index file for that date (weekend files exist only for special sessions) and (b) the Nifty 50
volume being a small fraction of the previous session's (a ~1-hour session)."""
from __future__ import annotations

import statistics
import sys
from datetime import date
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
RAW = (ROOT / "storage/raw/nse_index_close").as_posix()
MUHURAT = ["2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27", "2020-11-14",
           "2021-11-04", "2022-10-24", "2023-11-12", "2024-11-01", "2025-10-21"]
INDICES = ["Nifty 50", "Nifty Bank", "NIFTY Midcap 100", "NIFTY Smallcap 100", "India VIX"]


def load(con):
    # date from the file NAME (the requested date); see docs/methodology.md (month-first quirk)
    con.execute(f"""
        CREATE TEMP TABLE ic AS
        SELECT lower(trim("Index Name")) AS idx,
               strptime(regexp_extract(filename, 'ind_close_all_(\\d{{8}})', 1), '%d%m%Y')::DATE AS d,
               TRY_CAST(NULLIF(trim("Closing Index Value"), '-') AS DOUBLE) AS close,
               TRY_CAST(NULLIF(trim("Volume"), '-') AS DOUBLE) AS volume
        FROM read_csv('{RAW}/**/*.csv', header=true, all_varchar=true, filename=true, union_by_name=true)""")


def main() -> int:
    con = duckdb.connect()
    load(con)
    rows, verified = [], []
    for m in MUHURAT:
        prev = con.execute("SELECT max(d) FROM ic WHERE d < ?", [m]).fetchone()[0]
        n50 = dict(con.execute("SELECT d, volume FROM ic WHERE idx='nifty 50' AND d IN (?, ?)", [m, prev]).fetchall())
        md = date.fromisoformat(m)
        if md not in n50 or prev not in n50:
            print(f"{m}: NOT VERIFIED (missing file)"); continue
        vol_ratio = n50[md] / n50[prev]
        ok = vol_ratio < 0.4
        verified.append((m, str(prev), vol_ratio, ok))
        if not ok:
            continue
        for name in INDICES:
            r = con.execute("""SELECT a.close / b.close - 1 FROM ic a, ic b
                               WHERE a.idx = lower(?) AND b.idx = lower(?) AND a.d = ? AND b.d = ?""",
                            [name, name, m, prev]).fetchone()
            rows.append((m, name, None if r is None else r[0]))

    print("Session verification (Nifty 50 volume vs previous session):")
    for m, prev, vr, ok in verified:
        print(f"  {m} (prev {prev}): volume ratio {vr:5.1%}  {'OK one-hour session' if ok else 'REJECTED: not a short session'}")
    print("\nMuhurat move vs previous close (%):")
    print(f"{'date':<12}" + "".join(f"{n:>20}" for n in INDICES))
    for m in sorted({r[0] for r in rows}):
        print(f"{m:<12}" + "".join(f"{next((f'{100*x:+.2f}' for d, n, x in rows if d == m and n == i and x is not None), 'n/a'):>20}"
                                   for i in INDICES))
    print("\nSummary:")
    for i in INDICES:
        xs = [x for d, n, x in rows if n == i and x is not None]
        if not xs:
            continue
        up = sum(x > 0 for x in xs)
        print(f"  {i:<20} n={len(xs):>2}  up {up}/{len(xs)}  median {100*statistics.median(xs):+.2f}%  "
              f"mean {100*statistics.mean(xs):+.2f}%  min {100*min(xs):+.2f}%  max {100*max(xs):+.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
