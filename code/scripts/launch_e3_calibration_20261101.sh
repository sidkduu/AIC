#!/bin/bash
# E3 per-dataset background calibration (prereg §2): 3 seeds per dataset.
set -uo pipefail

ROOT=/home/DATA/ConnetAnalys/AIC
PY=/home/sziit/.conda/envs/flybody/bin/python
LAUNCH_LOG="$ROOT/logs/AIC-E3-cal-launch-20261101.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$ROOT/code/scripts" || exit 1
mkdir -p "$ROOT/logs"
echo "launch_start $(date '+%Y-%m-%dT%H:%M:%S')" | tee "$LAUNCH_LOG"
RIDS=(); PIDS=()

launch() {
  local ds=$1 input=$2 seed=$3
  local rid="AIC-E3-cal-${ds}-20261101-s${seed}"
  if [ -e "$ROOT/experiments/$rid" ] || [ -e "$ROOT/logs/$rid.log" ]; then
    echo "ABORT: artifacts exist for $rid" | tee -a "$LAUNCH_LOG"; exit 1
  fi
  "$PY" dynamics_l3.py --input-root "$input" --dataset "$ds" \
       --run-id "$rid" --output "$ROOT/experiments/$rid" \
       --configs Cabc_bal033 --seeds "$seed" \
       > "$ROOT/logs/${rid}.stdout" 2>&1 &
  PIDS+=($!); RIDS+=("$rid")
  echo "started $rid pid=$!" >> "$LAUNCH_LOG"
}

for s in 0 1 2; do
  launch BANC "$ROOT/inputs/BANC-v888" "$s"
  launch MCNS "$ROOT/inputs/MCNS-v1.0" "$s"
done

echo "launched ${#PIDS[@]} processes" | tee -a "$LAUNCH_LOG"
FAIL=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" || { FAIL=$((FAIL+1)); echo "nonzero_exit ${RIDS[$i]}" >> "$LAUNCH_LOG"; }
done
echo "all_exited $(date '+%Y-%m-%dT%H:%M:%S') failures=$FAIL" | tee -a "$LAUNCH_LOG"
for rid in "${RIDS[@]}"; do
  status=$("$PY" - "$ROOT/experiments/$rid/manifest.json" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1], encoding='utf-8')).get('status', 'NO_STATUS'))
except Exception:
    print('NO_MANIFEST')
PY
)
  echo "status $rid $status" | tee -a "$LAUNCH_LOG"
done
