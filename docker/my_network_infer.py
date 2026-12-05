#!/usr/bin/env python3
"""ATLAS challenge - CPU inference (runs inside the Docker image, no Internet needed).

    python3 my_network_infer.py -i MRIImages/im0.nii.gz -o MRIImages/output_network_image.nii.gz -s my_network.pt

-i / -o may also be folders: every *.nii.gz of the input folder is segmented and
written under the same name in the output folder. Output labels: 0 background,
1 liver, 2 tumour, on the voxel grid (affine and header) of the input image.
After an out-of-memory error an image is processed once more in low-memory mode;
in folder mode a failing image does not stop the others (exit code 1 at the end).
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas_seg.inference import Predictor, load_models, predict_file_with_retry  # noqa: E402


def available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def main():
    parser = argparse.ArgumentParser(description="ATLAS liver and tumour segmentation (CPU inference)")
    parser.add_argument("-i", "--input", type=str, required=True, help="input image filename (NIfTI) or folder")
    parser.add_argument("-o", "--output", type=str, required=True, help="output image filename (NIfTI) or folder")
    parser.add_argument("-s", "--state_dict", default="my_network.pt", help="model file to load")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all available)")
    parser.add_argument("--no-tta", action="store_true", help="disable test-time mirroring (about 4x faster)")
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads or available_cpus()))
    models, cfg = load_models(args.state_dict, device="cpu")
    predictor = Predictor(models, cfg, device="cpu", tta_axes=[] if args.no_tta else None, verbose=args.verbose)

    if os.path.isdir(args.input):
        names = sorted(n for n in os.listdir(args.input) if n.endswith((".nii.gz", ".nii")))
        os.makedirs(args.output, exist_ok=True)
        jobs = [(os.path.join(args.input, n), os.path.join(args.output, n)) for n in names]
    else:
        output = args.output
        if os.path.isdir(output):
            output = os.path.join(output, os.path.basename(args.input))
        jobs = [(args.input, output)]

    failed = []
    for in_path, out_path in jobs:
        t0 = time.time()
        try:
            seg = predict_file_with_retry(predictor, in_path, out_path)
        except Exception as exc:  # keep going with the other images of a folder
            if len(jobs) == 1:
                raise
            failed.append(in_path)
            print("ERROR %s: %r" % (in_path, exc), flush=True)
            continue
        print("%s -> %s | %.1f s | liver %d voxels | tumour %d voxels" % (
            in_path, out_path, time.time() - t0, int((seg > 0).sum()), int((seg == 2).sum())), flush=True)
    if failed:
        sys.exit("%d image(s) failed: %s" % (len(failed), ", ".join(failed)))


if __name__ == "__main__":
    main()
