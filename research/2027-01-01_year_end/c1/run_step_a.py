"""Step 3: the one sealed run of C1. Refuses to start twice once a loss has been computed."""
import json, sys
from datetime import date
import c1lib as C
FLAG = C.HERE / "step_a_LOSS_COMPUTED.flag"

def guard(ledger_lines, flag_exists, rerun):
    ev = [json.loads(x) for x in ledger_lines if x.strip()]; mine = [e for e in ev if e.get("test") == "C1" and e.get("window") == "step_a"]
    if flag_exists or any(e["event"] == "result" for e in mine): raise SystemExit("refused: a loss has been computed on step A")
    if any(e["event"] == "open" for e in mine) and not rerun: raise SystemExit("refused: step A already opened; --rerun-before-loss only after a crash with no loss computed")

def before_loss(sessions):
    assert sessions == 921, sessions
    FLAG.write_text(C.now())

A = date(2018, 2, 9)
if __name__ == "__main__":      # stages: open (ledger, then build), fit, score; each in its own process, one after another
    st, rerun = sys.argv[1], "--rerun-before-loss" in sys.argv; lines = C.LEDGER.read_text(encoding="utf-8").splitlines(); me = C.sha(C.HERE / "c1lib.py")
    assert json.loads((C.HERE / "reproduce_seen.json").read_text())["reproduced"]
    t = json.loads((C.HERE / "tests_passed.json").read_text()); assert t["passed"] and t["c1lib_sha256"] == me, "tests were not passed by this exact code"
    if st == "open":
        guard(lines, FLAG.exists(), rerun)
        C.append_ledger({"event": "reopen_before_loss" if rerun else "open", "test": "C1", "window": "step_a", "utc": C.now(), "c1lib_sha256": me, "frozen_nn_sha256": C.NN_SHA})
        C.build(C.STEP_A, C.HERE / "_step_a_panel.npz")
    else:
        guard(lines, FLAG.exists(), True); assert any('"open"' in x and '"C1"' in x for x in lines), "open the window first"
    if st == "fit": C.fit_stage("step_a", A, C.STEP_A[1])
    if st == "score":
        o = C.score_stage("step_a", A, C.STEP_A[1], before_loss); x = o["c1_vs_r1"]
        C.append_ledger({"event": "result", "test": "C1", "window": "step_a", "utc": C.now(), "gate": "G1c", "passed": o["gate_G1c"]["passed"], "loss_cut_pct": round(o["gate_G1c"]["loss_cut_pct"], 4),
                         "t": round(x["t_stat"], 3), "p_one_sided": x["p_value_one_sided"], "n_rows": o["n_rows"], "n_sessions": o["n_sessions"], "r1_vs_har_cut_pct": round(100 * o["r1_vs_har"]["loss_cut_pct"], 4)})
        C.show(o)
