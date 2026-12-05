#!/usr/bin/env bash
# Unzip the dataset (once) and preprocess it. CPU only, about 5-15 minutes.
# Extra arguments are passed to preprocess.py, e.g.  bash server/prepare_data.sh --workers 16
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
activate_env

if [[ ! -d "$RAW_DIR/imagesTr" ]]; then
  zip="$DATASET_ZIP"
  if [[ ! -f "$zip" ]]; then
    zip="$(ls "$DATA_DIR"/atlas-train-dataset*.zip 2>/dev/null | head -n 1 || true)"
  fi
  if [[ -z "$zip" || ! -f "$zip" ]]; then
    echo "[error] dataset zip not found in $DATA_DIR (upload it with local/upload_to_server.ps1)" >&2
    exit 1
  fi
  echo "[data] extracting $zip -> $DATA_DIR"
  if command -v unzip >/dev/null 2>&1; then
    unzip -q "$zip" -d "$DATA_DIR"
  else
    python -m zipfile -e "$zip" "$DATA_DIR"
  fi
fi

echo "[data] raw data: $RAW_DIR ($(ls "$RAW_DIR/imagesTr" | wc -l) images)"
python "$PROJECT_DIR/preprocess.py" --raw "$RAW_DIR" --out "$PRE_DIR" --workers "${WORKERS:-8}" "$@"
