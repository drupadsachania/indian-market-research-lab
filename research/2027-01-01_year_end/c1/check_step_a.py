"""After the sealed run: was it affected by edits another job made to the package meanwhile? Uses saved files only; fits nothing."""
import ast, subprocess, numpy as np, json
import c1lib as C
root = C.HERE.parents[2]
def funcs(src): return {n.name: ast.dump(n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
def sqls(src): return [ast.dump(n) for n in ast.walk(ast.parse(src)) if isinstance(n, ast.JoinedStr) and "CREATE OR REPLACE TEMP TABLE" in ast.dump(n) or isinstance(n, ast.JoinedStr) and "stock_base" in ast.dump(n)]
old = lambda f: subprocess.run(["git", "-C", str(root), "show", f"HEAD:python/imrl/roughness/{f}"], capture_output=True, text=True, encoding="utf-8").stdout
new = lambda f: (root / "python/imrl/roughness" / f).read_text(encoding="utf-8")
a, b = funcs(old("score.py")), funcs(new("score.py"))
for f in ("newey_west_tstat", "daily_mse_comparison", "qlike_comparison", "calibration_metrics"): print("score.py", f, "unchanged" if a[f] == b[f] else "CHANGED")
x, y = sqls(old("features.py")), sqls(new("features.py")); print("features.py SQL statements", len(x), "unchanged" if x == y else "CHANGED"); print("model/evaluate unchanged", all(old(f) == new(f) for f in ("model.py", "evaluate.py")))
p = C.load(C.HERE / "_step_a_panel.npz"); m = np.flatnonzero(p["target_valid"]); g = np.nan_to_num(p["G"][:, p["t"][m], p["j"][m]])
print("recurrent inputs at t equal R1 inputs, max diff", np.abs(g[0] - p["L_1"][m]).max(), np.abs(g[1] - (p["rise"] - p["fall"])[m]).max(), np.abs(g[2] - p["V_anom"][m]).max(), "market", np.nanmax(np.abs(p["mlr"][p["t"][m]] - p["mkt_L_1"][m])))
z = np.load(C.HERE / "step_a_forecasts.npz"); u, i = np.unique(z["session"], return_inverse=True); n = np.bincount(i)
L = {k: np.bincount(i, (z["y"] - z[k]) ** 2) / n for k in ("c1", "r1", "har")}; d = L["r1"] - L["c1"]; e = d - d.mean(); T = len(d)
v = e @ e / T + sum(2 * (1 - k / 11) * (e[k:] @ e[:-k]) / T for k in range(1, 11))
print(f"own calculation: C1 vs R1 {100 * d.mean() / L['r1'].mean():+.4f}% t {d.mean() / (v / T) ** .5:.3f} | sessions {T} rows {len(i)} | R1 loss {L['r1'].mean():.15f} (registered 26 Dec 0.184582305896033)")
print("C1 is the plain average:", np.abs(z["c1"] - (z["r1"] + z["mlp"] + z["gru"]) / 3).max()); q = np.argsort(-d); print("cut without the 10 best days %.3f%%" % (100 * np.delete(d, q[:10]).mean() / np.delete(L["r1"], q[:10]).mean()))
