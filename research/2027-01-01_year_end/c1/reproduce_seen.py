"""Step 1: the 26 Dec single-fit result, rebuilt from the frozen copy. Seen data only (8 Nov 2021 - 11 Dec 2026)."""
import json, sys, time
from datetime import date
import numpy as np
import c1lib as C
from imrl.roughness import model as M
from imrl.roughness.score import newey_west_tstat, daily_mse_comparison

if __name__ == "__main__":
    t0 = time.time(); p = C.load(C.HERE / '_seen_walk_panel.npz'); t, y, ok = p["t"], p["y_next"], p["target_valid"]
    cut = next(i for i, d in enumerate(p["sessions"]) if d >= date(2024, 7, 1)); v = cut - 70; T = len(p["sessions"])
    pk = lambda a, b: np.flatnonzero(ok & (t >= a) & (t < b))
    w2, a, va, c = pk(64, cut - 1), pk(64, v - 1), pk(v, cut - 1), pk(cut, T - 1)      # exactly the script's four sets
    print(f"load {time.time()-t0:.0f}s; test {p['sessions'][cut]}..{p['sessions'][-1]} {len(c):,} rows {len(set(t[c]))} days", flush=True)
    D = dict(X=p["X"], y=y, t=t, j=p["j"], G=p["G"], mlr=p["mlr"])
    # inputs of the recurrent net at t must be the linear formula's inputs at t
    k = np.concatenate([a, va, c]); g = p["G"][:, t[k], p["j"][k]]
    print("grid vs panel max diff", np.abs(g[0] - p["L_1"][k]).max(), np.abs(np.nan_to_num(g[1]) - (p["rise"] - p["fall"])[k]).max(), np.abs(g[2] - p["V_anom"][k]).max())
    nz = ~np.isfinite(g[1]); nt = ~np.isfinite(p['G'][1][t[c], p['j'][c]])
    print(f'rows without a validated return that the package keeps with fall = rise = 0: {nz.sum():,} of {len(k):,}; in the test set {nt.sum():,} of {len(c):,}')
    ols = lambda n: M.predict_ols(p["X"][c][:, :n], M.fit_ols(p["X"][w2][:, :n], y[w2]))
    P = {"HAR": ols(3), "linear": ols(13)}
    r = C.fit_nets(D, a, va, c, None); P["feed-forward"], P["recurrent"] = r["mlp"], r["gru"]
    P["average"] = (P["linear"] + P["feed-forward"] + P["recurrent"]) / 3
    yt = y[c]; den = ((yt - y[w2].mean()) ** 2).mean(); ref = (yt - P["linear"]) ** 2; exp = dict(zip(P, (.334, .348, .352, .346, .354)))
    out = {"rows": len(c), "sec_mlp": r["sec_mlp"], "sec_gru": r["sec_gru"], "models": {}}; good = True
    for n, q in P.items():
        e = (yt - q) ** 2; dd = np.array([(ref - e)[t[c] == d].mean() for d in np.unique(t[c])]); m, _, tt = newey_west_tstat(dd, 10); r2 = 1 - e.mean() / den
        dm = daily_mse_comparison(yt, q, P["linear"], t[c])
        o = out["models"][n] = dict(r2=r2, expected=exp[n], cut_vs_linear_pct=100 * m / ref.mean(), t=tt, daily_cut_pct=100 * dm["loss_cut_pct"]); good &= abs(r2 - exp[n]) <= .003
        print(f"{n:13s} R2 {r2:.4f} (expected {exp[n]:.3f}) cut vs linear {o['cut_vs_linear_pct']:+.2f}% t {tt:+.1f}", flush=True)
    cl = ~nt; out['average_cut_pct_without_those_rows'] = float(100 * (1 - ((yt - P['average'])[cl] ** 2).mean() / ref[cl].mean())); out['rows_no_valid_return'] = int(nt.sum()); print('average vs linear without those rows', round(out['average_cut_pct_without_those_rows'], 3), 'rows', int(cl.sum()))
    out["reproduced"] = bool(good); (C.HERE / "reproduce_seen.json").write_text(json.dumps(out, indent=1)); print("REPRODUCED" if good else "MISMATCH", f"peak {C.peak_gb():.2f} GB {time.time()-t0:.0f}s")
