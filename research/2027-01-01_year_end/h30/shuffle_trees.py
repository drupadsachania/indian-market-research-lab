"""Negative controls on the real development inputs, training targets shuffled within date. Information only.
python shuffle_trees.py B 0 12   -> variant B, draws 0..11 (minutes each)
python shuffle_trees.py A 0 200  -> variant A, draws 0..199"""
import sys

import h30_core as k
import numpy as np
from run_h30 import load_data

if __name__ == "__main__":
    v, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    p, D0 = k.load_panel(), load_data(k.CACHE / "data_dev.npz")
    rows, groups, c = [], [np.flatnonzero(D0.s == s) for s in np.unique(D0.s)], k.cost_cfg()
    for q in range(lo, hi):
        g, y = np.random.default_rng(100 + q), D0.y.copy()
        for m in groups:
            y[m] = y[g.permutation(m)]
        D = k.Data(D0.X, y, D0.s, D0.form, D0.FX, D0.refits)
        fits = [k.fit_refit(D, r, (v,)) for r in D.refits]
        b = k.backtest(p, D.form, {t: D.FX[t][0] for t, _ in D.form}, {t: s for r in fits for t, s in r["scores"][v].items()}, c)
        rows.append([b["ic"].mean(), b["gross_ex"].mean(), b["net_ex"].mean(), k.nw(b["ic"])[2], k.nw(b["gross_ex"])[2], k.nw(b["net_ex"])[2]])
        if v == "B":
            print(f"draw {q}: " + " ".join(f"{x:+.4f}" for x in rows[-1]), flush=True)
    R = np.array(rows)
    print(f"{v}, {len(R)} shuffles. columns: IC, gross, net, t(IC), t(gross), t(net)")
    print("mean        ", np.round(R.mean(0), 4)); print("sd          ", np.round(R.std(0, ddof=1), 4))
    print("se of mean  ", np.round(R.std(0, ddof=1) / len(R) ** .5, 4)); print("share t >= 2", np.round((R[:, 3:] >= 2).mean(0), 3))
