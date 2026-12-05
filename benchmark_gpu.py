#!/usr/bin/env python3
"""Measure training speed and GPU memory of candidate settings (GPU server, ~2-5 min).

Runs a few training iterations on random tensors for every combination of
--base-features and --patch-size and prints seconds/iteration, peak memory and
the resulting training time. Like train.py after an out-of-memory error, a
combination that does not fit is tried again with micro-batch 1, then with
micro-batch 1 + activation checkpointing; --all-modes measures every mode.
Use it once on the K80 node before choosing the settings of the long run.

Example:
    CUDA_VISIBLE_DEVICES=0 python benchmark_gpu.py --base-features 16 24 32
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# same allocator setting as train.py (must be set before CUDA is initialised)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas_seg.config import get_default_config  # noqa: E402
from atlas_seg.loss import DeepSupervisionLoss, RegionDiceBCELoss, deep_supervision_weights  # noqa: E402
from atlas_seg.memory import is_oom_error, release_memory  # noqa: E402
from atlas_seg.network import build_network, deep_supervision_scales  # noqa: E402
from atlas_seg.training import forward_backward, make_grad_scaler, optimizer_step  # noqa: E402


def bench(cfg, iters, warmup, use_amp, device, accumulate, checkpointing):
    model = build_network(cfg).to(device).train()
    model.set_checkpointing(checkpointing)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.99, nesterov=True)
    scaler = make_grad_scaler(use_amp)
    scales = deep_supervision_scales(cfg)
    criterion = DeepSupervisionLoss(RegionDiceBCELoss(), deep_supervision_weights(len(scales)))
    bs, patch = cfg["batch_size"], cfg["patch_size"]
    x = torch.randn(bs, 1, *patch, device=device)
    y = (torch.rand(bs, len(cfg["regions"]), *patch, device=device) > 0.7).float()
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for i in range(warmup + iters):
        torch.cuda.synchronize(device)
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        forward_backward(model, x, y, criterion, scales, scaler, accumulate, use_amp, True)
        optimizer_step(model, optimizer, scaler, 12.0)
        torch.cuda.synchronize(device)
        if i >= warmup:
            times.append(time.time() - t0)
    peak = torch.cuda.max_memory_allocated(device) / 2 ** 30
    return sum(times) / len(times), peak


def mode_name(batch_size, accumulate, checkpointing):
    micro = -(-batch_size // accumulate)
    name = "batch %d" % batch_size if micro == batch_size else "micro-batch %d x %d" % (micro, accumulate)
    return name + (" + checkpointing" if checkpointing else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-features", type=int, nargs="+", default=[16, 24, 32])
    ap.add_argument("--patch-size", type=int, nargs=3, action="append", metavar=("Z", "Y", "X"),
                    help="repeatable; default 64 160 160 and 48 192 192")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--amp", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--epochs", type=int, default=300, help="for the time estimate")
    ap.add_argument("--iters-per-epoch", type=int, default=250, help="for the time estimate")
    ap.add_argument("--all-modes", action="store_true",
                    help="also measure micro-batch / checkpointing when the normal mode fits")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("ERROR: no CUDA GPU visible - run this on the GPU server.")
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    cc = torch.cuda.get_device_capability(device)
    use_amp = args.amp == "on" or (args.amp == "auto" and cc[0] >= 7)
    total_gb = torch.cuda.get_device_properties(device).total_memory / 2 ** 30
    print("GPU: %s (cc %d.%d, %.1f GB) | AMP %s | batch %d" % (torch.cuda.get_device_name(device), cc[0], cc[1],
                                                             total_gb, use_amp, args.batch_size))
    modes = [(1, False)]
    if args.batch_size > 1:
        modes.append((args.batch_size, False))
    modes.append((args.batch_size, True))
    patches = args.patch_size or [[64, 160, 160], [48, 192, 192]]
    print("%-5s %-12s %-34s %8s %8s %12s" % ("base", "patch", "mode", "s/iter", "peak GB", "train time"))
    for patch in patches:
        for base in args.base_features:
            cfg = get_default_config()
            cfg.update(base_features=base, patch_size=list(patch), batch_size=args.batch_size)
            for accumulate, checkpointing in modes:
                fits = False
                try:
                    sec, peak = bench(cfg, args.iters, args.warmup, use_amp, device, accumulate, checkpointing)
                    hours = sec * args.iters_per_epoch * args.epochs / 3600
                    result = "%8.2f %8.2f %10.1f h" % (sec, peak, hours)
                    fits = True
                except (RuntimeError, MemoryError) as exc:
                    if not is_oom_error(exc):
                        raise
                    result = "%8s %8s %12s" % ("OOM", "-", "-")
                release_memory()
                print("%-5d %-12s %-34s %s" % (base, "x".join(map(str, patch)),
                                               mode_name(args.batch_size, accumulate, checkpointing), result),
                      flush=True)
                if fits and not args.all_modes:
                    break
    print("(train time = s/iter x %d iterations x %d epochs; data loading not included)" % (
        args.iters_per_epoch, args.epochs))


if __name__ == "__main__":
    main()
