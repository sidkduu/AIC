#!/bin/bash
# E2b main: all 292 sensory/afferent stimuli, selected r_stim, seeds 0-5.
# Usage: launch_e2b_main_20261101.sh <r_stim>
set -uo pipefail
ROOT=/home/DATA/ConnetAnalys/AIC
PY=/home/sziit/.conda/envs/flybody312/bin/python
INPUT=/home/DATASET/FAFB-v783
RS="${1:?usage: $0 <r_stim>}"
LAUNCH_LOG="$ROOT/logs/RAC-E2b-main-launch-20261101.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$ROOT/code" || exit 1
mkdir -p "$ROOT/logs"
echo "launch_start $(date '+%Y-%m-%dT%H:%M:%S') r_stim=$RS" | tee "$LAUNCH_LOG"
RIDS=(); PIDS=()
for s in 0 1 2 3 4 5; do
  rid="RAC-E2b-main-20261101-s${s}"
  if [ -e "$ROOT/experiments/$rid" ] || [ -e "$ROOT/logs/$rid.log" ]; then
    echo "ABORT: artifacts exist for $rid" | tee -a "$LAUNCH_LOG"; exit 1
  fi
  "$PY" dynamics_stim_response_e2b.py --input-root "$INPUT" --dataset FAFB \
       --run-id "$rid" --output "$ROOT/experiments/$rid" \
       --run --stim-top-n 292 --r-stim "$RS" \
       --r-e 4000 --f-mult 8 --bal 0.33 --seeds "$s" \
       > "$ROOT/logs/${rid}.stdout" 2>&1 &
  PIDS+=($!); RIDS+=("$rid")
  echo "started $rid pid=$!" >> "$LAUNCH_LOG"
done
echo "launched ${#PIDS[@]} processes" | tee -a "$LAUNCH_LOG"
FAIL=0
for i in "${!PIDS[@]}"; do wait "${PIDS[$i]}" || { FAIL=$((FAIL+1)); echo "nonzero_exit ${RIDS[$i]}" >> "$LAUNCH_LOG"; }; done
echo "all_exited $(date '+%Y-%m-%dT%H:%M:%S') failures=$FAIL" | tee -a "$LAUNCH_LOG"
for rid in "${RIDS[@]}"; do
  status=$("$PY" - "$ROOT/experiments/$rid/manifest.json" <<'PY'
import json, sys
try: print(json.load(open(sys.argv[1], encoding='utf-8')).get('status','NO_STATUS'))
except Exception: print('NO_MANIFEST')
PY
)
  echo "status $rid $status" | tee -a "$LAUNCH_LOG"
done
