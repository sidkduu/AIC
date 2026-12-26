#!/bin/bash
# Launch the frozen AIC E1 grid (prereg: project-infrastructure/docs/AIC-E1-prereg-20261101.md)
# 29 dynamics cells (one process per config × seed) + 1 structural QC run.
# Cap: 32 concurrent processes, one thread each.
set -uo pipefail

ROOT=/home/DATA/ConnetAnalys/AIC
PY=/home/sziit/.conda/envs/flybody/bin/python
INPUT=/home/DATASET/FAFB-v783
LAUNCH_LOG="$ROOT/logs/AIC-E1-launch-20261101.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$ROOT/code" || exit 1
mkdir -p "$ROOT/logs"

echo "launch_start $(date '+%Y-%m-%dT%H:%M:%S')" | tee "$LAUNCH_LOG"

RIDS=()
PIDS=()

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
  PIDS+=($!)
  RIDS+=("$rid")
  echo "started $rid pid=$! script=$script args=$*" >> "$LAUNCH_LOG"
}

# 1) Structural QC (input schema, sign distributions, L0 spectrum)
launch "AIC-E1-qc-20261101-a" dynamics_model.py --stages L0

# 2) Primary: Cabc_bal033, seeds 0-4
for s in 0 1 2 3 4; do
  launch "AIC-E1-primary-20261101-Cabc_bal033-s${s}" dynamics_l3.py \
         --configs Cabc_bal033 --seeds "$s"
done

# 3) Ladder: 8 secondary configs, seeds 0-2
for cfg in Ca Cb Cc Cab Cac Cabc Cabc_bal Cabc_bal05; do
  for s in 0 1 2; do
    launch "AIC-E1-ladder-20261101-${cfg}-s${s}" dynamics_l3.py \
           --configs "$cfg" --seeds "$s"
  done
done

echo "launched ${#PIDS[@]} processes" | tee -a "$LAUNCH_LOG"

FAIL=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    FAIL=$((FAIL + 1))
    echo "nonzero_exit ${RIDS[$i]}" >> "$LAUNCH_LOG"
  fi
done

echo "all_exited $(date '+%Y-%m-%dT%H:%M:%S') failures=$FAIL" | tee -a "$LAUNCH_LOG"
for rid in "${RIDS[@]}"; do
  status=$("$PY" - "$ROOT/experiments/$rid/manifest.json" <<'PY'
import json, sys
try:
    with open(sys.argv[1], encoding='utf-8') as f:
        m = json.load(f)
    print(m.get('status', 'NO_STATUS'))
except Exception as e:
    print('NO_MANIFEST')
PY
)
  echo "status $rid $status" | tee -a "$LAUNCH_LOG"
done
