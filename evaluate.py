#!/usr/bin/env python3
"""Score predictions (imXX.nii.gz) against the reference labels (lbXX.nii.gz).

Always prints liver/tumour Dice and the tumour-burden error; with --metrics-dir
pointing to the dataset's metric_calculation/ folder it also runs the official
ATLAS evaluator (Dice, 5 mm surface Dice, ASSD, Hausdorff for liver and tumour,
tumour burden), which needs MedPy, SimpleITK and pandas.

Example:
    python evaluate.py --pred experiments/unet3d/fold_temporal/validation \
        --labels data/atlas-train-dataset-1.0.1/train/labelsTr \
        --metrics-dir data/atlas-train-dataset-1.0.1/metric_calculation
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas_seg.evaluation import evaluate_folder  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="folder with imXX.nii.gz predictions")
    ap.add_argument("--labels", required=True, help="folder with lbXX.nii.gz reference labels")
    ap.add_argument("--metrics-dir", default=None, help="metric_calculation/ folder of the dataset")
    ap.add_argument("--out", default=None, help="where to write metrics_summary.json (default: --pred)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    evaluate_folder(args.pred, args.labels, metrics_dir=args.metrics_dir, out_dir=args.out, num_threads=args.threads)


if __name__ == "__main__":
    main()
