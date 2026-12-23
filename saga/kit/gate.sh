#!/bin/bash
# saga/kit/gate.sh CMD ...          a small job (a test, a block): at most 6 at once on the whole machine, 4 threads and 3 GB each. It waits for a free place, then runs the command.
# saga/kit/gate.sh -big CMD ...     finished frames, or a join: at most 2 at once, 9 threads and 5 GB each.
# A job that wants more than that is killed; the desktop is not. Together they never get more than two thirds of the memory. Many builders on somebody's own machine: nothing heavy runs without this.
# Needs systemd (user session) and flock. The numbers fit 32 GB and 32 threads: GATE_N, GATE_T, GATE_M (small), GATE_BN, GATE_BT, GATE_BM (big) change them.
D=${XDG_RUNTIME_DIR:-/tmp}/saga-gate; mkdir -p "$D"; N=${GATE_N:-6}; T=${GATE_T:-4}; M=${GATE_M:-3G}; K=s; P=10
if [ "$1" = -big ]; then shift; N=${GATE_BN:-2}; T=${GATE_BT:-9}; M=${GATE_BM:-5G}; K=b; P=15; fi
[ -z "$1" ] && { sed -n 2,6p "$0"; exit 1; }
[ -e "$D/capped" ] || { systemctl --user set-property --runtime saga.slice MemoryMax=66% MemorySwapMax=0 && touch "$D/capped"; }
while :; do
  for i in $(seq 1 "$N"); do
    exec 9>"$D/$K$i"
    if flock -n 9; then
      systemd-run --user --scope -q --slice=saga.slice -p MemoryMax="$M" -p MemorySwapMax=0 nice -n $P env NUMBA_NUM_THREADS="$T" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$@" 9>&-; r=$?
      [ $r = 137 ] && echo "gate: killed. It asked for more than $M, or somebody stopped it." >&2
      exit $r
    fi
    exec 9>&-
  done
  sleep .7
done
