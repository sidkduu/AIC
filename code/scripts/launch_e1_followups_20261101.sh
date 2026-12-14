#!/bin/bash
# Launch pre-registered E1 follow-on stages (prereg §8): exp1, exp2, exp3, criticality.
# One process per seed per entry point; 12 processes total, one thread each.
set -uo pipefail

ROOT=/home/DATA/ConnetAnalys/AIC
PY=/home/sziit/.conda/envs/flybody/bin/python
INPUT=/home/DATASET/FAFB-v783
LAUNCH_LOG="$ROOT/logs/AIC-E1-followups-launch-20261101.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$ROOT/code/scripts" || exit 1
mkdir -p "$ROOT/logs"

echo "launch_start $(date '+%Y-%m-%dT%H:%M:%S')" | tee "$LAUNCH_LOG"
RIDS=(); PIDS=()

launch() {
  local rid=$1 script=$2
  shift 2
  if [ -e "$ROOT/experiments/$rid" ] || [ -e "$ROOT/logs/$rid.log" ]; then
    echo "ABORT: run artifacts already exist for $rid" | tee -a "$LAUNCH_LOG"
    exit 1
  fi
  "$PY" "$script" --input-root "$INPUT" --dataset FAFB --run-id "$rid" \
       --output "$ROOT/experiments/$rid" "$@" \
       > "$ROOT/logs/${rid}.stdout" 2>&1 &
  PIDS+=($!); RIDS+=("$rid")
  echo "started $rid pid=$! script=$script args=$*" >> "$LAUNCH_LOG"
}

for s in 0 1 2; do
  launch "AIC-E1-exp1-20261101-s${s}" dynamics_l3_experiments.py --exp 1 --seeds "$s"
  launch "AIC-E1-exp2-20261101-s${s}" dynamics_l3_experiments.py --exp 2 --seeds "$s"
  launch "AIC-E1-exp3-20261101-s${s}" dynamics_l3_experiments.py --exp 3 --seeds "$s"
  launch "AIC-E1-crit-20261101-s${s}" dynamics_criticality.py --seeds "$s"
done

echo "launched ${#PIDS[@]} processes" | tee -a "$LAUNCH_LOG"
FAIL=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    FAIL=$((FAIL + 1)); echo "nonzero_exit ${RIDS[$i]}" >> "$LAUNCH_LOG"
  fi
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
