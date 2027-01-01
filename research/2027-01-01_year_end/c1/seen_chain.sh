. ./env.sh
set -e
"$PY" reproduce_seen.py > reproduce_seen.log 2>&1
D=$("$PY" -c "import c1lib as C; s=C.load(C.HERE/'_seen_walk_panel.npz')['sessions']; print(s[752], s[782])")
for d in $D; do "$PY" walk_seen.py noise $d; done > noise_build.log 2>&1
"$PY" test_c1.py > test_c1.log 2>&1
grep -q "ALL PASSED" test_c1.log
"$PY" walk_seen.py fit > walk_seen.log 2>&1
"$PY" walk_seen.py score >> walk_seen.log 2>&1
