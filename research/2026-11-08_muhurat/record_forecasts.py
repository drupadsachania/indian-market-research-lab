"""Pre-register Muhurat 2026 forecasts (must run before 14:05 IST, 08:35 UTC, on 2026-11-08).

Directions, ranges and probabilities are derived mechanically from study.py's verified history
(11 sessions, 2015-2025). Today's conflicting signals are recorded as contrary evidence, not used
to adjust the numbers, so the outcome tests the base-rate method itself."""
from __future__ import annotations

import glob
from datetime import date, datetime

from imrl import db
from imrl.config import load_settings
from imrl.forecasts import record

LOCK_UTC = datetime(2026, 11, 8, 8, 35)  # NSE/CMTR/76941: pre-open order entry from 14:05 IST
REF_FILE = glob.glob("storage/raw/nse_index_close/2026/*/dda38fe8067e_ind_close_all_06112026.csv")[0]
REF = {line.split(",")[0]: float(line.split(",")[5]) for line in open(REF_FILE, encoding="utf-8").read().splitlines()[1:]}

EVIDENCE = ("11 past Muhurat sessions 2015-2025, each verified by NSE's published file and a "
            "Nifty 50 volume of 9-25% of the prior session (study.py, study_output.txt). Move measured "
            "from the previous regular close to the Muhurat close. {stat}")
CONTRARY = ("Nifty 50 rallied 7 straight sessions, +8.6% in the week to 6 Nov (profit-taking risk). "
            "India VIX rose 12.1% on 6 Nov to 17.47 vs a 5-year median of 14.07 (hedging demand). "
            "Breadth on 6 Nov was negative despite Nifty +2.0%: 972 advances vs 1,735 declines (EQ), "
            "and mid and small caps fell. PTI reported a global sell-off on 6 Nov. Nifty 50 is -4.2% YTD.")
LIMITS = ("n = 9-11 with no out-of-sample validation. Sessions span different regimes. A one-hour, "
          "low-volume session. The pattern may reflect symbolic festive buying plus the market's general "
          "upward drift. Correlation, not a causal mechanism. Probability = Laplace-smoothed historical "
          "frequency (k+1)/(n+2), uncalibrated.")
LAPLACE = "Laplace-smoothed historical frequency (k+1)/(n+2) over verified past Muhurat sessions; uncalibrated"

FORECASTS = [
    ("Nifty 50", "up", -0.0063, 0.0088, 10 / 13, "Nifty 50: up 9/11, median +0.47%, min -0.63%, max +0.88%."),
    ("Nifty Bank", "up", -0.0125, 0.0128, 9 / 13, "Nifty Bank: up 8/11, median +0.41%, min -1.25%, max +1.28%."),
    ("NIFTY Midcap 100", "up", 0.0011, 0.0109, 10 / 11, "Midcap 100: up 9/9, median +0.66%, min +0.11%, max +1.09%."),
    ("NIFTY Smallcap 100", "up", 0.0052, 0.0156, 10 / 11, "Smallcap 100: up 9/9, median +1.12%, min +0.52%, max +1.56%."),
    ("NIFTY Smallcap 100", "outperform", None, None, 10 / 11,
     "Smallcap 100 beat Nifty 50 in 9/9 sessions (benchmark: Nifty 50 Muhurat move)."),
    ("India VIX", "none", None, None, None,
     "India VIX: up 7/11, moves -3.40%..+7.45%: no defensible direction, so no call (insufficient evidence)."),
]


def main():
    settings = load_settings()
    con = db.connect(settings)
    ids = []
    for inst, direction, lo, hi, p, stat in FORECASTS:
        ids.append(record(settings, con, locks_before_utc=LOCK_UTC, event="muhurat-2026 (Samvat 2083)",
                          instrument=inst, horizon="Muhurat session 2026-11-08 vs close 2026-11-06",
                          reference_date=date(2026, 11, 6), reference_value=REF[inst],
                          target_date=date(2026, 11, 8), direction=direction, range_low=lo, range_high=hi,
                          probability=p, probability_method=LAPLACE if p is not None else None,
                          confidence="low", evidence=EVIDENCE.format(stat=stat), contrary_evidence=CONTRARY,
                          limitations=LIMITS, model_version="muhurat-base-rate-v1"))
    for (inst, direction, lo, hi, p, _), fid in zip(FORECASTS, ids):
        rng = "" if lo is None else f" range [{100*lo:+.2f}%, {100*hi:+.2f}%]"
        print(f"{fid[:8]}  {inst:<20} {direction:<10} ref {REF[inst]:>10,.2f}{rng}"
              + ("" if p is None else f"  p={p:.2f}"))
    con.close()


if __name__ == "__main__":
    main()
