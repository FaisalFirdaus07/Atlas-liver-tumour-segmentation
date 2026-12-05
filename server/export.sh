#!/usr/bin/env bash
# Build the Docker submission folder from trained weights and pack the results.
#   bash server/export.sh              -> uses fold "all"
#   bash server/export.sh all temporal -> ensemble of both models (slower on CPU)
# FORCE=1 allows writing into an existing submission folder.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
activate_env

FOLDS=("$@")
if [[ ${#FOLDS[@]} -eq 0 ]]; then FOLDS=(all); fi
ARGS=()
for fold in "${FOLDS[@]}"; do
  ckpt="$EXP_DIR/fold_$fold/checkpoint_final.pt"
  if [[ ! -f "$ckpt" ]]; then echo "[error] $ckpt not found (training not finished?)" >&2; exit 1; fi
  ARGS+=(-c "$ckpt")
done

SUB_DIR="$PROJECT_DIR/submission"
OUT="$SUB_DIR/atlas-docker"
mkdir -p "$SUB_DIR"
python "$PROJECT_DIR/export_model.py" "${ARGS[@]}" -o "$OUT" --sample-image "$RAW_DIR/imagesTr/im0.nii.gz" \
  ${FORCE:+--force}
tar -czf "$SUB_DIR/atlas-docker.tar.gz" -C "$SUB_DIR" atlas-docker

# small archive with logs, curves and validation metrics (for the report)
( cd "$PROJECT_DIR" && tar -czf "$SUB_DIR/results_summary.tar.gz" --ignore-failed-read \
    $(ls -d logs experiments/*/fold_*/training_log.csv experiments/*/fold_*/progress.png \
           experiments/*/fold_*/config.json experiments/*/fold_*/validation/*.json 2>/dev/null) )
echo "[export] $SUB_DIR/atlas-docker.tar.gz and $SUB_DIR/results_summary.tar.gz are ready"
echo "         download them with local/download_from_server.ps1"
