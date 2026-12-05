#!/usr/bin/env bash
# Show GPU usage and the last lines of every training log.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv 2>/dev/null \
  || echo "(nvidia-smi not available on $(hostname))"
shopt -s nullglob
for log in "$LOG_DIR"/train_fold_*.log; do
  pid_file="${log%.log}.pid"
  state="not running"
  if [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
    state="running, pid $(cat "$pid_file")"
  fi
  echo
  echo "== $(basename "$log")  [$state]"
  grep -E "^epoch|\[done\]|\[eval\]|\[val\]|\[oom\]|Error|ERROR|Traceback" "$log" | tail -n 4
  oom_count="$(grep -c "^\[oom\]" "$log" || true)"
  if [[ "$oom_count" != "0" ]]; then
    echo "   ($oom_count out-of-memory messages in this log: grep '\[oom\]' $log)"
  fi
done
