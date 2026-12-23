#!/usr/bin/env bash
# Build a second Docker submission folder with the post-processing chosen by tune_postprocess.py.
#   bash server/export_tuned.sh              -> model of fold "all"
#   bash server/export_tuned.sh all temporal -> ensemble of both models
# Reads $EXP_DIR/fold_temporal/tuning/recommended_postprocess.json (override with REC=...).
# Writes submission/atlas-docker-tuned/, submission/atlas-docker-tuned.tar.gz and
# submission/tuning_report.tar.gz; local/download_from_server.ps1 downloads them with the rest.
# The untuned submission/atlas-docker/ is left as it is. FORCE=1 rebuilds an existing tuned folder.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
activate_env

REC="${REC:-$EXP_DIR/fold_temporal/tuning/recommended_postprocess.json}"
if [[ ! -f "$REC" ]]; then echo "[error] $REC not found - run first: bash server/tune.sh" >&2; exit 1; fi

FOLDS=("$@")
if [[ ${#FOLDS[@]} -eq 0 ]]; then FOLDS=(all); fi
ARGS=()
for fold in "${FOLDS[@]}"; do
  ckpt="$EXP_DIR/fold_$fold/checkpoint_final.pt"
  if [[ ! -f "$ckpt" ]]; then echo "[error] $ckpt not found (training not finished?)" >&2; exit 1; fi
  ARGS+=(-c "$ckpt")
done

# thresholds, minimum tumour size and TTA axes from the JSON file
read -r DECISION TL TT MM TTA < <(python - "$REC" <<'EOF'
import json, sys
rec = json.load(open(sys.argv[1]))
inf = rec["inference"]
print(rec["decision"], inf["thresholds"][0], inf["thresholds"][1], inf["min_tumour_mm3"],
      ",".join(str(a) for a in inf["tta_axes"]) or "none")
EOF
)
echo "[export_tuned] $REC: decision $DECISION, thresholds liver $TL tumour $TT, min tumour $MM mm3, TTA axes $TTA"
if [[ "$DECISION" != "tuned" ]]; then
  echo "[export_tuned] the tuning recommends keeping the default post-processing: the normal"
  echo "               submission (bash server/export.sh) is already the right one. Nothing to do."
  exit 0
fi
TTA_ARGS=(--tta-axes)
if [[ "$TTA" != "none" ]]; then TTA_ARGS+=(${TTA//,/ }); fi

SUB_DIR="$PROJECT_DIR/submission"
OUT="$SUB_DIR/atlas-docker-tuned"
mkdir -p "$SUB_DIR"
python "$PROJECT_DIR/export_model.py" "${ARGS[@]}" -o "$OUT" --sample-image "$RAW_DIR/imagesTr/im0.nii.gz" \
  --thresholds "$TL" "$TT" --min-tumour-mm3 "$MM" "${TTA_ARGS[@]}" ${FORCE:+--force}
tar -czf "$SUB_DIR/atlas-docker-tuned.tar.gz" -C "$SUB_DIR" atlas-docker-tuned

TUNE_DIR="$(dirname "$REC")"
( cd "$TUNE_DIR" && tar -czf "$SUB_DIR/tuning_report.tar.gz" --ignore-failed-read \
    $(ls report.md recommended_postprocess.json grid_summary.csv grid_per_case.csv leave_one_out.csv \
         official_metrics.json tuning_curve.png 2>/dev/null) )
echo "[export_tuned] $SUB_DIR/atlas-docker-tuned.tar.gz and $SUB_DIR/tuning_report.tar.gz are ready"
echo "               download them with local/download_from_server.ps1"
