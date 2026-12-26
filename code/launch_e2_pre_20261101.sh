#!/bin/bash
# E2 stimulus-intensity pre-experiment, one process per seed (pre-reg §5).
set -uo pipefail

ROOT=/home/DATA/ConnetAnalys/AIC
PY=/home/sziit/.conda/envs/flybody/bin/python
INPUT=/home/DATASET/FAFB-v783
LAUNCH_LOG="$ROOT/logs/RAC-E2-pre-launch-20261101.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$ROOT/code" || exit 1
mkdir -p "$ROOT/logs"

echo "launch_start $(date '+%Y-%m-%dT%H:%M:%S')" | tee "$LAUNCH_LOG"
RIDS=(); PIDS=()

launch() {
  local rid=$1; shift
  if [ -e "$ROOT/experiments/$rid" ] || [ -e "$ROOT/logs/$rid.log" ]; then
    echo "ABORT: artifacts exist for $rid" | tee -a "$LAUNCH_LOG"; exit 1
  fi
  "$PY" dynamics_stim_response.py --input-root "$INPUT" --dataset FAFB \
       --run-id "$rid" --output "$ROOT/experiments/$rid" \
       --pre --r-e 4000 --f-mult 8 --bal 0.33 --seeds "$1" \
       > "$ROOT/logs/${rid}.stdout" 2>&1 &
  PIDS+=($!); RIDS+=("$rid")
  echo "started $rid pid=$!" >> "$LAUNCH_LOG"
}

for s in 0 1 2 3 4; do
  launch "RAC-E2-pre-20261101-s${s}" "$s"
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
