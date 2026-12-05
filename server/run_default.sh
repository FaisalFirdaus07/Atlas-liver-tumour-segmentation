#!/usr/bin/env bash
# Default plan for the 2 x K80 node, both trainings run in parallel:
#   GPU 0: fold "temporal" (train 2012-2018, validate on the 15 cases of 2019-2020)
#          -> estimate of the performance on the (recent) test set
#   GPU 1: fold "all" (60 cases) -> model for the Docker submission
# Extra arguments go to train.py for both runs, e.g.  bash server/run_default.sh --epochs 200
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$DIR/train.sh" temporal 0 "$@"
bash "$DIR/train.sh" all 1 "$@"
