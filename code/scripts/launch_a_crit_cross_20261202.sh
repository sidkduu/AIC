#!/bin/bash
# A supplement: criticality anchor check on BANC and MCNS, 3 seeds each.
# Uses the same criticality pipeline as E1; --quick = bal 0.33, drive 4000 Hz.
set -uo pipefail

ROOT=/home/DATA/ConnetAnalys/AIC
PY=/home/sziit/.conda/envs/flybody312/bin/python
LAUNCH_LOG="$ROOT/logs/AIC-A-crit-cross-launch-20261202.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$ROOT/code/scripts" || exit 1
mkdir -p "$ROOT/logs"

echo "launch_start $(date '+%Y-%m-%dT%H:%M:%S')" | tee "$LAUNCH_LOG"
RIDS=(); PIDS=()
for DS in BANC MCNS; do
  case "$DS" in
    BANC) INPUT="$ROOT/inputs/BANC-v888" ;;
    MCNS) INPUT="$ROOT/inputs/MCNS-v1.0" ;;
  esac
  for s in 0 1 2; do
    rid="AIC-A-crit-${DS}-20261202-s${s}"
    if [ -e "$ROOT/experiments/$rid" ] || [ -e "$ROOT/logs/$rid.log" ]; then
      echo "ABORT: artifacts exist for $rid" | tee -a "$LAUNCH_LOG"; exit 1
    fi
    "$PY" dynamics_criticality.py --input-root "$INPUT" --dataset "$DS" \
         --run-id "$rid" --output "$ROOT/experiments/$rid" \
         --quick --seeds "$s" \
         > "$ROOT/logs/${rid}.stdout" 2>&1 &
    PIDS+=($!); RIDS+=("$rid")
    echo "started $rid pid=$! dataset=$DS seed=$s" >> "$LAUNCH_LOG"
  done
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
