#!/usr/bin/env python3
"""Segment NIfTI images with trained checkpoint(s) or an exported my_network.pt.

Several -m arguments build an ensemble (probabilities are averaged).

Examples:
    python predict.py -m experiments/unet3d/fold_all/checkpoint_final.pt -i some_folder/ -o predictions/
    python predict.py -m submission/atlas-docker/my_network.pt -i im0.nii.gz -o seg_im0.nii.gz --device cpu
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas_seg.inference import Predictor, load_models, predict_file_with_retry  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", action="append", required=True, help="checkpoint or bundle (repeatable)")
    ap.add_argument("-i", "--input", required=True, help="NIfTI file or folder of *.nii.gz")
    ap.add_argument("-o", "--output", required=True, help="output file or folder")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    ap.add_argument("--tta-axes", type=int, nargs="*", default=None, help="mirror axes for TTA (0=z, 1=y, 2=x)")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--step", type=float, default=None, help="sliding-window step as a fraction of the patch")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    ap.add_argument("--save-probabilities", action="store_true", help="also write <name>_probs.npz")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    models, cfg = load_models(args.model, device=device)
    tta = [] if args.no_tta else args.tta_axes
    predictor = Predictor(models, cfg, device=device, tta_axes=tta, step=args.step, verbose=True)
    print("[predict] %d model(s) on %s, TTA axes %s, step %.2f" % (len(models), device, predictor.tta_axes,
                                                                  predictor.step), flush=True)

    if os.path.isdir(args.input):
        names = sorted(n for n in os.listdir(args.input) if n.endswith(".nii.gz"))
        os.makedirs(args.output, exist_ok=True)
        jobs = [(os.path.join(args.input, n), os.path.join(args.output, n)) for n in names]
    else:
        out = args.output
        if os.path.isdir(out) or out.endswith(("/", "\\")):
            out = os.path.join(out, os.path.basename(args.input))
        jobs = [(args.input, out)]

    t0 = time.time()
    failed = []
    for in_path, out_path in jobs:
        probs = out_path[: -len(".nii.gz")] + "_probs.npz" if args.save_probabilities else None
        try:
            predict_file_with_retry(predictor, in_path, out_path, probs)
        except Exception as exc:  # keep going with the other images of a folder
            if len(jobs) == 1:
                raise
            failed.append(os.path.basename(in_path))
            print("[predict] ERROR %s: %r" % (in_path, exc), flush=True)
    print("[predict] %d image(s) in %.1f s" % (len(jobs) - len(failed), time.time() - t0), flush=True)
    if failed:
        sys.exit("[predict] %d image(s) failed: %s" % (len(failed), ", ".join(failed)))


if __name__ == "__main__":
    main()
