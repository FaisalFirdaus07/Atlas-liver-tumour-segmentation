#!/usr/bin/env bash
# Shared paths for the server scripts. Every variable can be overridden from the
# environment, e.g.  EXP_DIR=$PWD/experiments/exp2 bash server/train.sh all 1
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv}"
DATA_DIR="${DATA_DIR:-$PROJECT_DIR/data}"
DATASET_ZIP="${DATASET_ZIP:-$DATA_DIR/atlas-train-dataset-1.0.1.zip}"
DATASET_DIR="${DATASET_DIR:-$DATA_DIR/atlas-train-dataset-1.0.1}"
RAW_DIR="${RAW_DIR:-$DATASET_DIR/train}"
METRICS_DIR="${METRICS_DIR:-$DATASET_DIR/metric_calculation}"
PRE_DIR="${PRE_DIR:-$DATA_DIR/preprocessed}"
EXP_DIR="${EXP_DIR:-$PROJECT_DIR/experiments/unet3d_regions}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/logs}"

export PIP_NO_CACHE_DIR=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
# limits the fragmentation of PyTorch's GPU memory cache (fewer out-of-memory errors)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"

activate_env() {
  if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
    echo "[error] $VENV_DIR not found - run first: bash server/setup_env.sh" >&2
    exit 1
  fi
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
}
