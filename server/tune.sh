#!/usr/bin/env bash
# Tune the post-processing (thresholds, minimum tumour size) on a validation fold.
#   bash server/tune.sh [fold] [gpu] [extra tune_postprocess.py arguments]
#   fold: temporal (default) or 0..4        gpu: index from nvidia-smi (default 0)
# Runs in the background with nohup; log: logs/tune_<fold>.log
# FOREGROUND=1 runs it in the foreground instead.
# About 25 min on one K80 for 2 checkpoints x 15 cases, then 10-20 min of CPU work.
# Running it again reuses the cached probabilities.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
activate_env

FOLD="${1:-temporal}"
GPU="${2:-0}"
shift $(( $# >= 2 ? 2 : $# ))

mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/tune_${FOLD}.log"
PID_FILE="$LOG_DIR/tune_${FOLD}.pid"
export CUDA_VISIBLE_DEVICES="$GPU"
CMD=(python -u "$PROJECT_DIR/tune_postprocess.py" --fold "$FOLD" --exp-dir "$EXP_DIR" --preprocessed "$PRE_DIR"
     --raw "$RAW_DIR" --metrics-dir "$METRICS_DIR" "$@")

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "[tune] already running (pid $(cat "$PID_FILE")): tail -f $LOG"
  exit 0
fi

if [[ "${FOREGROUND:-0}" == "1" ]]; then
  "${CMD[@]}" 2>&1 | tee -a "$LOG"
else
  echo "[$(date '+%F %T')] host $(hostname) GPU $GPU: ${CMD[*]}" >> "$LOG"
  nohup "${CMD[@]}" >> "$LOG" 2>&1 &
  echo $! > "$PID_FILE"
  echo "[tune] fold $FOLD on GPU $GPU started, pid $! -> $LOG"
  echo "       follow it with:  tail -f $LOG"
  echo "       result:          $EXP_DIR/fold_$FOLD/tuning/report.md"
fi
