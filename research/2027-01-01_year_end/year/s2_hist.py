"""Breadth and dispersion for one earlier year (argument), for context. 2016 is impossible: stock history starts Nov 2015."""
from panel import *
idx = json.load(open(os.path.join(HERE, "year_2026.json"), encoding="utf-8"))["index"]["indices"]["NIFTY_500"]["by_year"]
for y in map(int, sys.argv[1:]):
    P = load(f"h{y}", dt.date(y - 1, 9, 15), dt.date(y, 12, 31)); S = year_stats(P, y, idx[str(y)])
    json.dump(S["stats"], open(os.path.join(TMP, f"breadth_{y}.json"), "w"), default=clean)
    s = S["stats"]; print(y, s["n"], "excl", s["n_excluded"], "up", round(s["share_up"], 3), "med", round(s["median"], 3), "beat", round(s["share_beat_n500"], 3), "spread", round(s["spread_p90_p10"], 2), flush=True)
    os.remove(cache(f"h{y}"))
