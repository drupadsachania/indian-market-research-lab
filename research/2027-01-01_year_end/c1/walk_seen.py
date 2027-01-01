"""Step 2: dress rehearsal of the walk-forward pipeline on seen data. Same code path as the sealed run. Stages: build, fit, score."""
import sys
from datetime import date
import c1lib as C
A = date(2024, 2, 16)      # first scored outcome; first refit at session 563 = 63 warm-up + 500
if __name__ == "__main__":
    st = sys.argv[1]
    if st == "build": C.build(C.SEEN, C.HERE / "_seen_walk_panel.npz")
    if st == "noise": C.build(C.SEEN, C.HERE / f"_noise_{sys.argv[2]}.npz", corrupt_after=date.fromisoformat(sys.argv[2]))
    if st == "fit": C.fit_stage("seen_walk", A, C.SEEN[1])
    if st == "score": C.show(C.score_stage("seen_walk", A, C.SEEN[1]))
