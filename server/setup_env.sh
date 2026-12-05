#!/usr/bin/env bash
# Create the Python environment for the GPU node used here (CentOS 7, 2 x Tesla K80,
# NVIDIA driver 470 = CUDA 11.4).
#
# Why these versions: the K80 is compute capability 3.7 (sm_37). Recent PyTorch
# wheels no longer ship sm_37 kernels and need a newer glibc than CentOS 7 has.
# torch 1.12.1+cu113 still contains sm_37 kernels, runs on driver 470 and is a
# manylinux2014 (glibc 2.17) wheel.
#
# Run once, on a machine that can reach the Internet and sees the project folder
# (a login node on the same shared file system is fine):   bash server/setup_env.sh
# Options (environment variables):
#   PYTHON=/path/to/python3.x   use this interpreter (3.8 - 3.10) as the base
#   USE_MINIFORGE=1             ignore system Pythons, use a Python 3.10 stored in
#                               the project folder (works on every node that sees it)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

TORCH_VERSION="${TORCH_VERSION:-1.12.1}"
TORCH_CUDA="${TORCH_CUDA:-cu113}"
MINIFORGE_DIR="${MINIFORGE_DIR:-$PROJECT_DIR/.miniforge3}"
CONDA_PY_DIR="$MINIFORGE_DIR/envs/py310"
MINIFORGE_URL="https://github.com/conda-forge/miniforge/releases/download/23.11.0-0/Miniforge3-23.11.0-0-Linux-x86_64.sh"

# /tmp is small on the GPU node (8 GB) and the CUDA build of torch is ~2 GB:
# keep pip's temporary files inside the project folder.
export TMPDIR="$PROJECT_DIR/.tmp"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

usable_python() {  # python 3.8 - 3.10 with venv support
  "$1" - <<'EOF' >/dev/null 2>&1
import sys, venv, ensurepip
sys.exit(0 if (3, 8) <= sys.version_info[:2] <= (3, 10) else 1)
EOF
}

find_python() {
  if [[ -n "${PYTHON:-}" ]]; then echo "$PYTHON"; return 0; fi
  if [[ -x "$CONDA_PY_DIR/bin/python3" ]] && usable_python "$CONDA_PY_DIR/bin/python3"; then
    echo "$CONDA_PY_DIR/bin/python3"; return 0
  fi
  # the Miniforge installer already ships Python 3.10: use it, no extra download needed
  if [[ -x "$MINIFORGE_DIR/bin/python3" ]] && usable_python "$MINIFORGE_DIR/bin/python3"; then
    echo "$MINIFORGE_DIR/bin/python3"; return 0
  fi
  if [[ "${USE_MINIFORGE:-0}" == "1" ]]; then return 1; fi
  local cand
  for cand in python3.10 python3.9 python3.8 python3; do
    if command -v "$cand" >/dev/null 2>&1 && usable_python "$(command -v "$cand")"; then
      command -v "$cand"; return 0
    fi
  done
  return 1
}

if ! PY="$(find_python)"; then
  if [[ ! -x "$MINIFORGE_DIR/bin/conda" ]]; then
    echo "[setup] no Python 3.8-3.10 found -> installing Miniforge into $MINIFORGE_DIR"
    if command -v curl >/dev/null 2>&1; then
      curl -fsSL "$MINIFORGE_URL" -o "$TMPDIR/miniforge.sh"
    else
      wget -q "$MINIFORGE_URL" -O "$TMPDIR/miniforge.sh"
    fi
    bash "$TMPDIR/miniforge.sh" -b -p "$MINIFORGE_DIR"
  fi
  if usable_python "$MINIFORGE_DIR/bin/python3"; then
    PY="$MINIFORGE_DIR/bin/python3"   # Python 3.10 of the Miniforge base installation
  else
    echo "[setup] creating a Python 3.10 environment in $CONDA_PY_DIR"
    "$MINIFORGE_DIR/bin/conda" clean -y -q --packages --tarballs || true  # drop broken downloads
    "$MINIFORGE_DIR/bin/conda" create -y -q -p "$CONDA_PY_DIR" python=3.10
    PY="$CONDA_PY_DIR/bin/python3"
  fi
fi
echo "[setup] base interpreter: $PY ($("$PY" --version 2>&1))"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$PY" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade "pip<24.1" "setuptools<70" wheel

echo "[setup] installing torch ${TORCH_VERSION}+${TORCH_CUDA} (about 2 GB, takes a while)"
pip install "torch==${TORCH_VERSION}+${TORCH_CUDA}" --extra-index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"

# pillow >= 11 has no wheels for glibc 2.17 (CentOS 7) and does not compile with its old gcc:
# pin the last versions with manylinux2014 wheels and prefer wheels over source builds
pip install --prefer-binary "pillow==10.4.0" "contourpy<1.3.3" numpy==1.23.5 scipy==1.10.1 nibabel==5.1.0 \
    matplotlib==3.7.5
echo "[setup] installing the packages of the official metric script (optional)"
pip install --prefer-binary SimpleITK==2.2.1 pandas==1.5.3 || echo "[warn] SimpleITK/pandas failed: official metrics disabled"
pip install --prefer-binary MedPy==0.4.0 || pip install --prefer-binary MedPy || echo "[warn] MedPy failed: official metrics disabled"

echo "[setup] environment ready in $VENV_DIR"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  python "$PROJECT_DIR/check_env.py" || true
else
  echo "[setup] no GPU on this machine: run  'source $VENV_DIR/bin/activate && python check_env.py'  on the GPU node"
fi
