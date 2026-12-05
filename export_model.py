#!/usr/bin/env python3
"""Bundle trained checkpoint(s) into my_network.pt and build a self-contained Docker folder.

The folder has the layout the organisers expect (Dockerfile, requirements.txt,
check_pytorch.py, my_network_infer.py, my_network.pt, MRIImages/) plus the
atlas_seg inference modules, so `docker build -t <name> .` works inside it.

Example (on the server, after training):
    python export_model.py -c experiments/unet3d/fold_all/checkpoint_final.pt -o submission/atlas-docker
Several -c build an ensemble (slower on CPU, usually slightly better).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import OrderedDict

import torch

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from atlas_seg.config import architecture_signature, config_to_json  # noqa: E402
from atlas_seg.inference import BUNDLE_FORMAT, CHECKPOINT_FORMAT, load_models, read_model_file  # noqa: E402
from atlas_seg.utils import torch_load  # noqa: E402

INFERENCE_MODULES = ["__init__.py", "config.py", "io_utils.py", "preprocessing.py", "network.py",
                     "inference.py", "memory.py", "postprocess.py", "utils.py"]
DOCKER_TEMPLATE = ["Dockerfile", "requirements.txt", "check_pytorch.py", "my_network_infer.py",
                   "my_network_train.py", "unet.py", "README.md", ".dockerignore"]


def checkpoint_info(path):
    """Fold/epoch metadata of a training checkpoint (no absolute paths: they would leak server details)."""
    info = {"file": os.path.join(os.path.basename(os.path.dirname(os.path.abspath(path))), os.path.basename(path))}
    state = torch_load(path, map_location="cpu")
    if isinstance(state, dict) and state.get("format") == CHECKPOINT_FORMAT:
        info.update(fold=state.get("fold"), epochs=state.get("epoch"),
                    n_train_cases=len(state.get("train_ids") or []), n_val_cases=len(state.get("val_ids") or []))
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--checkpoint", action="append", required=True, help="checkpoint_final.pt (repeatable)")
    ap.add_argument("-o", "--out-dir", default=os.path.join(PROJECT_DIR, "submission", "atlas-docker"))
    ap.add_argument("--tta-axes", type=int, nargs="*", default=None, help="mirror TTA axes stored in the bundle")
    ap.add_argument("--step", type=float, default=None)
    ap.add_argument("--thresholds", type=float, nargs=2, default=None, metavar=("LIVER", "TUMOUR"))
    ap.add_argument("--min-tumour-mm3", type=float, default=None)
    ap.add_argument("--sample-image", default=None, help="optional NIfTI copied into MRIImages/ for testing")
    ap.add_argument("--force", action="store_true", help="allow writing into a non-empty --out-dir")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    if os.path.isdir(out_dir) and os.listdir(out_dir) and not args.force:
        sys.exit("ERROR: %s is not empty. Choose another --out-dir or pass --force to overwrite its files." % out_dir)

    cfg, states = None, []
    for path in args.checkpoint:
        this_cfg, this_states = read_model_file(path)
        if cfg is None:
            cfg = this_cfg
        elif architecture_signature(cfg) != architecture_signature(this_cfg):
            sys.exit("ERROR: %s has a different architecture/preprocessing than %s" % (path, args.checkpoint[0]))
        for state in this_states:
            states.append(OrderedDict((k, v.detach().float().contiguous() if v.is_floating_point() else v)
                                      for k, v in state.items()))

    inf = cfg["inference"]
    if args.tta_axes is not None:
        inf["tta_axes"] = list(args.tta_axes)
    if args.step is not None:
        inf["step"] = args.step
    if args.thresholds is not None:
        inf["thresholds"] = list(args.thresholds)
    if args.min_tumour_mm3 is not None:
        inf["min_tumour_mm3"] = args.min_tumour_mm3

    os.makedirs(os.path.join(out_dir, "atlas_seg"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "MRIImages"), exist_ok=True)
    for name in DOCKER_TEMPLATE:
        shutil.copy2(os.path.join(PROJECT_DIR, "docker", name), os.path.join(out_dir, name))
    for name in INFERENCE_MODULES:
        shutil.copy2(os.path.join(PROJECT_DIR, "atlas_seg", name), os.path.join(out_dir, "atlas_seg", name))
    if args.sample_image:
        shutil.copy2(args.sample_image, os.path.join(out_dir, "MRIImages", os.path.basename(args.sample_image)))

    info = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoints": [checkpoint_info(p) for p in args.checkpoint],
        "torch_version": torch.__version__,
    }
    bundle = {"format": BUNDLE_FORMAT, "config_json": config_to_json(cfg), "models": states,
              "info_json": json.dumps(info)}
    bundle_path = os.path.join(out_dir, "my_network.pt")
    torch.save(bundle, bundle_path)

    # sanity check: the bundle must load and build on CPU exactly like inside Docker
    models, _ = load_models(bundle_path, device="cpu")
    size_mb = os.path.getsize(bundle_path) / 2 ** 20
    print("[export] %s: %d model(s), %.1f MB" % (bundle_path, len(models), size_mb))
    print("[export] inference settings: %s" % json.dumps(inf))
    print("[export] Docker folder ready: %s" % out_dir)
    print("         cd %s && docker build -t atlas_seg ." % out_dir)


if __name__ == "__main__":
    main()
