#!/bin/bash
# E3 per-dataset main propagation run: REAL vs RG-deg, paired zero-stimulus control.
# Usage: launch_e3_main_20261101.sh <BANC|MCNS> <input-root> <r_e> <f_mult> <r_stim>
set -uo pipefail
ROOT=/home/DATA/ConnetAnalys/AIC
PY=/home/sziit/.conda/envs/flybody/bin/python
DS="${1:?dataset}"; INPUT="${2:?input root}"; RE="${3:?r_e}"; FM="${4:?f_mult}"; RS="${5:?r_stim}"
LAUNCH_LOG="$ROOT/logs/RAC-E3-main-${DS}-launch-20261101.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$ROOT/code" || exit 1
mkdir -p "$ROOT/logs"
echo "launch_start $(date '+%Y-%m-%dT%H:%M:%S') $DS r_e=$RE f=$FM r_stim=$RS" | tee "$LAUNCH_LOG"
RIDS=(); PIDS=()
for s in 0 1 2 3 4 5; do
  rid="RAC-E3-main-${DS}-20261101-s${s}"
  if [ -e "$ROOT/experiments/$rid" ] || [ -e "$ROOT/logs/$rid.log" ]; then
    echo "ABORT: artifacts exist for $rid" | tee -a "$LAUNCH_LOG"; exit 1
  fi
  "$PY" dynamics_e3.py --input-root "$INPUT" --dataset "$DS" \
       --run-id "$rid" --output "$ROOT/experiments/$rid" \
       --r-stim "$RS" --r-e "$RE" --f-mult "$FM" --bal 0.33 --seeds "$s" \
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
