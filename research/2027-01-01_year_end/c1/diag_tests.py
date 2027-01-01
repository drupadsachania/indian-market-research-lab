"""Why two tests failed (seen data only)."""
import numpy as np, c1lib as C, test_c1 as T
from imrl.roughness import model as M
p = T.panel(); f = T.F0; y = p["y_next"]
q = T.panel(T.sess()[f])
key = lambda P, k: {(a, b): v for a, b, v in zip(P["session_date"][k], P["instrument_id"][k], P["y_next"][k])}
for leak in (0, 1, 80):
    for nm, i in (("train", 0), ("val", 1)):
        a, b = (key(P, C.split(P["t"], P["t_out"], P["target_valid"], f, leak)[i]) for P in (p, q))
        print(f"leak {leak:2d} {nm}: rows {len(a)} / {len(b)}, targets changed by noise {sum(abs(v - b.get(k, 99)) > 1e-12 for k, v in a.items())}", flush=True)
tr, va, te = T.small(p, f); last = int(p["t"][tr].max()); den = ((y[te] - y[tr].mean()) ** 2).mean()
print("mean y: train %.4f val %.4f test %.4f; R2 of a constant at the val mean %.4f" % (y[tr].mean(), y[va].mean(), y[te].mean(), 1 - ((y[te] - y[va].mean()) ** 2).mean() / den))
R = {k: [] for k in ("lin", "mlp", "gru", "c1")}; S = {k: [] for k in R}
for s in range(12):
    rg = np.random.default_rng(100 + s); ys = y.copy()
    for a in (tr, va): ys[a] = y[rg.permutation(a)]
    r = C.fit_nets(T.dat(p, ys), tr, va, te, last); l = M.predict_ols(p["X"][te], M.fit_ols(p["X"][tr], ys[tr])); g = dict(lin=l, mlp=r["mlp"], gru=r["gru"]); g["c1"] = (g["lin"] + g["mlp"] + g["gru"]) / 3
    for k, v in g.items():
        R[k].append(1 - ((y[te] - v) ** 2).mean() / den); e = v - v.mean(); z = y[te] - y[te].mean(); S[k].append(1 - ((z - e) ** 2).mean() / (z ** 2).mean())
for k in R: print(k, "R2 vs train mean:", np.round(R[k], 3), "mean %.4f | level removed:" % np.mean(R[k]), np.round(S[k], 3), "mean %.4f se %.4f" % (np.mean(S[k]), np.std(S[k], ddof=1) / 12 ** .5), flush=True)
