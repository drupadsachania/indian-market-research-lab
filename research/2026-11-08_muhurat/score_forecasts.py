"""Score the pre-registered Muhurat 2026 forecasts against NSE's file for 2026-11-08.
Written BEFORE the session so scoring is mechanical. Run: uv run python research/2026-11-08_muhurat/score_forecasts.py"""
from __future__ import annotations

import json
import sys

from imrl import db
from imrl.config import load_settings
from imrl.forecasts import score, verify

EVENT = "muhurat-2026 (Samvat 2083)"


def main() -> int:
    settings = load_settings()
    con = db.connect(settings)
    if bad := verify(settings, con):
        print(f"INTEGRITY FAILURE, refusing to score: {bad}")
        return 2
    ev = None
    for line in open(settings.raw_dir / "_manifests" / "fetch_manifest.jsonl", encoding="utf-8"):
        e = json.loads(line)
        if e["source_id"] == "nse_index_close" and e["target_date"] == "2026-11-08" and e["outcome"] in ("archived", "duplicate_content"):
            ev = e
    if ev is None:
        print("NSE file for 2026-11-08 not archived yet: data unavailable, nothing scored.")
        return 1
    rows = (settings.root / ev["local_path"]).read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("Index Name,Index Date"), "unexpected file header"
    close = {r.split(",")[0]: float(r.split(",")[5]) for r in rows[1:] if r.split(",")[5] not in ("", "-")}
    dates = {r.split(",")[1] for r in rows[1:]}
    print(f"source file {ev['file_id'][:12]} dated {sorted(dates)} ({len(rows) - 1} indices)")

    fcs = con.execute("""SELECT forecast_id, instrument, direction, reference_value, probability FROM forecasts
                         WHERE event = ? ORDER BY created_at_utc, instrument, direction""", [EVENT]).fetchall()
    bench = close["Nifty 50"] / next(f[3] for f in fcs if f[1] == "Nifty 50") - 1
    hits, briers = [], []
    for fid, inst, direction, ref, p in fcs:
        if inst not in close:
            print(f"{inst:<20} {direction:<10} actual UNAVAILABLE in source file, not scored")
            continue
        r = score(con, fid, close[inst], source_file_id=ev["file_id"],
                  benchmark_return=bench if direction == "outperform" else None)
        extra = f" vs Nifty 50 {100*bench:+.2f}%" if direction == "outperform" else ""
        print(f"{inst:<20} {direction:<10} {ref:>10,.2f} -> {close[inst]:>10,.2f}  {100*r['return']:+.2f}%{extra}  "
              f"direction {'n/a' if r['direction_correct'] is None else ('HIT' if r['direction_correct'] else 'MISS')}"
              f"  range {'n/a' if r['in_range'] is None else ('IN' if r['in_range'] else 'OUT')}"
              + ("" if r["brier"] is None else f"  brier {r['brier']:.3f}"))
        if r["direction_correct"] is not None:
            hits.append(r["direction_correct"])
        if r["brier"] is not None:
            briers.append(r["brier"])
    print(f"\ndirectional hits {sum(hits)}/{len(hits)}; mean Brier {sum(briers)/len(briers):.3f} "
          f"(0 = perfect; 0.25 = always saying 50%)" if hits else "nothing scored")
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
