"""H30 runner.

Development:  python run_h30.py
Holdout (study owner only, once, after the gate passes): first append to ../ledger.jsonl
    {"event": "holdout_open", "hypothesis": "H30", "variant": "<A|B|C>", "opened_at_utc": "..."}
then:         python run_h30.py --stage holdout --variant <A|B|C> --open-holdout"""
import argparse
import json
import sys
import time

import h30_core as k                 # first: sets one BLAS thread
import numpy as np

def save_data(f, D):
    np.savez(f, X=D.X, y=D.y, s=D.s, form=np.array(D.form), refits=np.array(D.refits),
             **{f"u{t}": v[0] for t, v in D.FX.items()}, **{f"x{t}": v[1] for t, v in D.FX.items()})


def load_data(f):
    z = np.load(f)
    form = [tuple(map(int, x)) for x in z["form"]]
    return k.Data(z["X"], z["y"], z["s"], form, {t: (z[f"u{t}"], z[f"x{t}"]) for t, _ in form}, z["refits"].tolist())


def run_all(D, which):
    """Refits one after another in this process. Seeds depend only on the refit session, so order does not matter."""
    out = []
    for q in D.refits:
        out.append(k.fit_refit(D, q, which))
        print(f"  refit {q} done", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "holdout"], default="dev")
    ap.add_argument("--variant", choices=["A", "B", "C"])
    ap.add_argument("--open-holdout", action="store_true")
    ap.add_argument("--tag", default="", help="suffix of the output file")
    a = ap.parse_args()
    if not k.protocol_hash_ok():
        sys.exit("PROTOCOL.md does not match the hash locked in the ledger")
    hold = a.stage == "holdout"
    out = k.HERE / f"result_{a.stage}{a.tag}.json"
    if hold and (k.HERE / "result_holdout.json").exists():
        sys.exit("the holdout has already been opened")
    t0 = time.time()
    p = k.load_panel(k.HOLDOUT_END if hold else k.DEV_CUTOFF, open_holdout=a.open_holdout, variant=a.variant)
    print(f"panel {p.r.shape} {p.dates[0]}..{p.dates[-1]} {time.time()-t0:.0f}s {p.meta}", flush=True)
    D = k.build_data(p, k.HOLDOUT_START if hold else None)
    f = k.CACHE / f"data_{a.stage}.npz"
    save_data(f, D)
    print(f"rows {len(D.y)}, first row {p.dates[D.s[0]]}, formations {len(D.form)}: {p.dates[D.form[0][0]]}..{p.dates[D.form[-1][0]]}, "
          f"last outcome {p.dates[D.form[-1][1]+1]}, refits {[str(p.dates[r]) for r in D.refits]} {time.time()-t0:.0f}s", flush=True)
    variants = [a.variant] if hold else ["A", "B", "C"]
    which = tuple(v for v in "AB" if v in variants or "C" in variants)
    fits = run_all(D, which)
    print(f"fitted {time.time()-t0:.0f}s", flush=True)
    sc = {v: {t: s for r in fits for t, s in r["scores"][v].items()} for v in which}
    if "C" in variants:
        sc["C"] = k.blend(sc["A"], sc["B"])
    sc["cmp"] = k.comparison_scores(D)
    c = k.cost_cfg()
    cols = {t: D.FX[t][0] for t, _ in D.form}
    res, series = {}, {}
    for v in variants + ["cmp"]:
        b = k.backtest(p, D.form, cols, sc[v], c)
        b2 = k.backtest(p, D.form, cols, sc[v], c, drop_below=-0.25)
        m2, _, t2 = k.nw(b2["net_ex"])
        res[v] = {**k.summary(b), "sensitivity_without_moves_below_-25pct": {"net_excess": m2, "t": t2}}
        series[v] = {q: b[q].tolist() for q in ("gross_ex", "net_ex", "cost", "uni", "ic", "to", "n")} | {"trade_date": b["trade_date"]}
    fi = [{"refit": str(p.dates[r["refit"]]), "rows": r["rows"], "last_row": str(p.dates[r["max_row"]]),
           "last_outcome": str(p.dates[r["max_row"] + k.H_TGT]), **{v: r[v] for v in which}} for r in fits]
    gate = None
    if not hold:
        ok = {v: res[v]["t"] for v in variants if res[v]["t"] >= 2.0}
        gate = {"passed": sorted(ok), "to_holdout": max(ok, key=ok.get) if ok else None}
    json.dump({"stage": a.stage, "panel": p.meta, "gate": gate, "results": res, "fits": fi, "series": series, "inputs": k.INPUTS},
              open(out, "w", encoding="utf-8"), indent=1)
    np.savez(k.CACHE / f"scores_{a.stage}{a.tag}.npz", **{f"{v}_{t}": s for v in sc for t, s in sc[v].items()})
    print(f"{out.name} written, gate {gate}, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
