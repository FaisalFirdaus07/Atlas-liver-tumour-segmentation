#!/usr/bin/env bash
# Start (or resume) the training of one fold on one GPU.
#   bash server/train.sh <fold> <gpu> [extra train.py arguments]
#   fold: 0..4, temporal or all        gpu: index from nvidia-smi (0 or 1)
# Runs in the background with nohup (it keeps running after you log out).
# FOREGROUND=1 runs it in the foreground instead (e.g. inside a batch job).
#
# If train.py stops (e.g. a CPU-time limit of 720 min on a shared interactive
# node), run the same command again: it continues from checkpoint_latest.pt
# (saved every epoch). Safe to call again: nothing happens when the fold is
# running or finished.
#
# Automatic restart is OFF by default. Enable it only where the administrators
# of the server allow long runs (e.g. inside a batch job or after their approval):
#   AUTO_RESTART=1      restart train.py when it is killed or crashes
#   MAX_RESTARTS=100    maximum number of restarts (with AUTO_RESTART=1)
#   RESTART_DELAY=60    seconds between a crash and the restart
# Never restarted after exit code 0 (finished), 3 (out of GPU memory, see README)
# or 3 failures in a row within 5 minutes of the start (configuration error).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
activate_env

FOLD="${1:?usage: bash server/train.sh <fold> <gpu> [train.py args]}"
GPU="${2:-0}"
shift $(( $# >= 2 ? 2 : $# ))

mkdir -p "$LOG_DIR" "$EXP_DIR"
LOG="$LOG_DIR/train_fold_${FOLD}.log"
PID_FILE="$LOG_DIR/train_fold_${FOLD}.pid"
FINAL="$EXP_DIR/fold_${FOLD}/checkpoint_final.pt"

CMD=(python -u "$PROJECT_DIR/train.py" --preprocessed "$PRE_DIR" --output "$EXP_DIR" --fold "$FOLD"
     --raw "$RAW_DIR" --metrics-dir "$METRICS_DIR" --resume "$@")
export CUDA_VISIBLE_DEVICES="$GPU"

stamp() { date '+%F %T'; }

run_with_restarts() {
  local restarts=0 fast_failures=0 code=0 start=0 child=""
  trap 'echo "[$(stamp)] [train] stop requested"; kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; exit 143' TERM INT HUP
  while true; do
    echo "[$(stamp)] host $(hostname) GPU $GPU: ${CMD[*]}"
    start=$(date +%s)
    "${CMD[@]}" &
    child=$!
    code=0
    wait "$child" || code=$?
    echo "[$(stamp)] [train] train.py exited with code $code after $(( $(date +%s) - start )) s"
    if [[ $code -eq 0 ]]; then
      echo "[$(stamp)] [train] fold $FOLD finished"
      return 0
    fi
    if [[ $code -eq 3 ]]; then
      echo "[$(stamp)] [train] stopped because of out-of-memory errors (exit code 3): see the [oom] lines; no restart"
      return 3
    fi
    if (( $(date +%s) - start < ${FAST_FAILURE_SECONDS:-300} )); then fast_failures=$((fast_failures + 1)); else fast_failures=0; fi
    if (( fast_failures >= 3 )); then
      echo "[$(stamp)] [train] 3 failures in a row shortly after the start: look at the error above; no restart"
      return "$code"
    fi
    if [[ "${AUTO_RESTART:-0}" != "1" ]]; then
      echo "[$(stamp)] [train] automatic restart is off: to continue, run the same command again"
      echo "                      (it resumes from checkpoint_latest.pt)"
      return "$code"
    fi
    restarts=$((restarts + 1))
    if (( restarts > ${MAX_RESTARTS:-100} )); then
      echo "[$(stamp)] [train] more than ${MAX_RESTARTS:-100} restarts; giving up"
      return "$code"
    fi
    echo "[$(stamp)] [train] restart $restarts in ${RESTART_DELAY:-60} s (continues from checkpoint_latest.pt)"
    sleep "${RESTART_DELAY:-60}"
  done
}

if [[ "${_TRAIN_SUPERVISOR:-0}" == "1" ]]; then  # background child started below
  run_with_restarts
  exit $?
fi

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "[train] fold $FOLD is already running (pid $(cat "$PID_FILE"))"
  exit 0
fi
if [[ -f "$FINAL" && "${FORCE:-0}" != "1" ]]; then
  echo "[train] fold $FOLD is already finished: $FINAL (FORCE=1 to run train.py again)"
  exit 0
fi

if [[ "${FOREGROUND:-0}" == "1" ]]; then
  run_with_restarts 2>&1 | tee -a "$LOG"
else
  _TRAIN_SUPERVISOR=1 nohup bash "${BASH_SOURCE[0]}" "$FOLD" "$GPU" "$@" >> "$LOG" 2>&1 &
  echo $! > "$PID_FILE"
  echo "[train] fold $FOLD on GPU $GPU started, pid $! -> $LOG"
  echo "        follow it with:  tail -f $LOG"
  echo "        stop it with:    kill \$(cat $PID_FILE)"
fi
