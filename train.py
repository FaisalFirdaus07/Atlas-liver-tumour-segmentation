#!/usr/bin/env python3
"""Train the region-based 3D U-Net for one fold (GPU server only).

The script refuses to start when no CUDA GPU is visible (unless --allow-cpu is
given), so it cannot silently start training on a laptop.

Out-of-memory errors do not stop the run: the failed iteration is repeated with
micro-batches, then with activation checkpointing, then (when another process
holds GPU memory) after a pause; a batch that still fails is skipped. Only
when 10 batches in a row have been skipped does the next failure stop the run,
with exit code 3 (resumable). See atlas_seg/memory.py.

Typical use on a node with 2 x Tesla K80:
    CUDA_VISIBLE_DEVICES=0 python train.py --preprocessed data/preprocessed --output experiments/unet3d \
        --fold temporal --raw data/atlas-train-dataset-1.0.1/train --resume
Outputs in <output>/fold_<fold>/: checkpoint_latest.pt (resume), checkpoint_best.pt,
checkpoint_final.pt, training_log.csv, progress.png, validation/ (full-volume
predictions + metrics).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import zlib

# Must be set before CUDA is initialised: limits the fragmentation of PyTorch's GPU memory cache.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas_seg.config import (PREPROCESSING_KEYS, config_from_json, config_to_json, deep_update,  # noqa: E402
                              get_default_config)
from atlas_seg.data import PatchDataset, PreprocessedCases, get_split, load_preprocessed_index, worker_init_fn  # noqa: E402
from atlas_seg.evaluation import evaluate_folder  # noqa: E402
from atlas_seg.inference import CHECKPOINT_FORMAT, Predictor, predict_file_with_retry  # noqa: E402
from atlas_seg.loss import DeepSupervisionLoss, RegionDiceBCELoss, deep_supervision_weights  # noqa: E402
from atlas_seg.memory import (OOM_EXIT_CODE, OutOfMemoryAbort, TrainingMemoryPolicy,  # noqa: E402
                              describe_gpu_memory, release_memory, retry_on_oom)
from atlas_seg.network import build_network, deep_supervision_scales, describe_network  # noqa: E402
from atlas_seg.training import make_grad_scaler, train_one_epoch, validate  # noqa: E402
from atlas_seg.utils import (atomic_torch_save, format_seconds, load_json, save_json, set_seed,  # noqa: E402
                             strip_module_prefix, torch_load)

LOG_FIELDS = ["epoch", "lr", "train_loss", "val_loss", "dice_liver", "dice_tumour", "dice_mean", "ema_dice",
              "micro_batch", "checkpointing", "oom", "skipped", "epoch_seconds", "timestamp"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preprocessed", required=True, help="output folder of preprocess.py")
    ap.add_argument("--output", required=True, help="experiment folder; fold_<fold>/ is created inside")
    ap.add_argument("--fold", required=True, help="0..4, temporal or all (see splits.json)")
    ap.add_argument("--raw", default=None, help="raw train folder (imagesTr/, labelsTr/) for the final validation")
    ap.add_argument("--metrics-dir", default=None, help="metric_calculation/ folder of the dataset")
    ap.add_argument("--config", default=None, help="JSON file overriding the defaults of atlas_seg/config.py")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--iters-per-epoch", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--base-features", type=int)
    ap.add_argument("--patch-size", type=int, nargs=3, metavar=("Z", "Y", "X"))
    ap.add_argument("--lr", type=float)
    ap.add_argument("--amp", choices=["auto", "on", "off"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--workers", type=int, default=8, help="DataLoader worker processes")
    ap.add_argument("--multi-gpu", action="store_true", help="nn.DataParallel over all visible GPUs")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoint_latest.pt when it exists")
    ap.add_argument("--no-final-validation", action="store_true")
    ap.add_argument("--save-probabilities", action="store_true", help="also store validation probabilities (.npz)")
    ap.add_argument("--accumulate", type=int, default=1,
                    help="split every batch into N micro-batches from the start (less GPU memory, same batch size)")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="activation checkpointing from the start (much less GPU memory, ~30%% slower)")
    ap.add_argument("--oom-max-wait", type=float, default=120.0,
                    help="minutes to wait when another process holds the GPU memory (0 = do not wait)")
    ap.add_argument("--allow-cpu", action="store_true", help="debug only: allow training without a CUDA GPU")
    return ap.parse_args()


def build_config(args, index):
    cfg = get_default_config()
    if args.config:
        deep_update(cfg, load_json(args.config))
    for key in PREPROCESSING_KEYS:  # fixed by the preprocessed data
        if cfg[key] != index["config"][key]:
            print("[config] %s taken from the preprocessed data: %s" % (key, index["config"][key]))
        cfg[key] = index["config"][key]
    overrides = {
        "epochs": args.epochs, "iters_per_epoch": args.iters_per_epoch, "batch_size": args.batch_size,
        "base_features": args.base_features, "patch_size": list(args.patch_size) if args.patch_size else None,
        "lr": args.lr, "amp": args.amp, "seed": args.seed,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    return cfg


def make_checkpoint(model, optimizer, scaler, policy, cfg, epoch, ema, best_ema, rows, fold, train_ids, val_ids,
                    full=True):
    state = {
        "format": CHECKPOINT_FORMAT,
        "config_json": config_to_json(cfg),
        "epoch": int(epoch),
        "model": strip_module_prefix(model.state_dict()),
        "fold": str(fold),
        "train_ids": list(train_ids),
        "val_ids": list(val_ids),
        "ema": ema,
        "best_ema": best_ema,
        "memory_policy": policy.state_dict(),
    }
    if full:
        state["optimizer"] = optimizer.state_dict()
        state["scaler"] = scaler.state_dict()
        state["log"] = rows
    return state


def append_csv(path, row):
    if os.path.isfile(path):
        with open(path, newline="") as f:
            header = next(csv.reader(f), None)
        if header != LOG_FIELDS:  # written by an older version (fewer columns): rewrite with the current ones
            with open(path, newline="") as f:
                old_rows = list(csv.DictReader(f))
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
                writer.writeheader()
                writer.writerows({k: r.get(k, "") or "" for k in LOG_FIELDS} for r in old_rows)
    new_file = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def plot_progress(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    epochs = [r["epoch"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(epochs, [r["train_loss"] for r in rows], label="train loss", color="#1f77b4")
    ax1.plot(epochs, [r["val_loss"] if r["val_loss"] != "" else np.nan for r in rows], label="val loss", color="#ff7f0e")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax2 = ax1.twinx()
    for key, color in (("dice_liver", "#2ca02c"), ("dice_tumour", "#d62728"), ("ema_dice", "#000000")):
        ax2.plot(epochs, [r[key] if r[key] != "" else np.nan for r in rows], label=key, color=color,
                 linestyle="--" if key == "ema_dice" else "-")
    ax2.set_ylabel("pseudo Dice (validation patches)")
    ax2.set_ylim(0, 1)
    lines = ax1.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax1.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def run_final_validation(model, cfg, device, fold_dir, val_ids, raw_dir, metrics_dir, save_probabilities):
    image_dir = os.path.join(raw_dir, "imagesTr")
    label_dir = os.path.join(raw_dir, "labelsTr")
    out_dir = os.path.join(fold_dir, "validation")
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    predictor = Predictor([model], cfg, device=device, verbose=True)
    print("[val] full-volume inference on %d validation cases -> %s" % (len(val_ids), out_dir), flush=True)
    for cid in val_ids:
        out_path = os.path.join(out_dir, cid + ".nii.gz")
        if os.path.isfile(out_path):
            continue
        probs_path = os.path.join(out_dir, cid + "_probs.npz") if save_probabilities else None
        predict_file_with_retry(predictor, os.path.join(image_dir, cid + ".nii.gz"), out_path, probs_path)
    evaluate_folder(out_dir, label_dir, metrics_dir=metrics_dir, out_dir=out_dir)


def main():
    args = parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit("ERROR: no CUDA GPU visible. Training must run on the GPU server (see README.md).\n"
                 "       --allow-cpu exists only for debugging.")

    index = load_preprocessed_index(args.preprocessed)
    train_ids, val_ids = get_split(args.preprocessed, args.fold)
    fold_dir = os.path.join(args.output, "fold_%s" % args.fold)
    os.makedirs(fold_dir, exist_ok=True)
    latest_path = os.path.join(fold_dir, "checkpoint_latest.pt")
    final_path = os.path.join(fold_dir, "checkpoint_final.pt")

    resume_state = None
    if os.path.isfile(latest_path):
        if not args.resume:
            sys.exit("ERROR: %s exists. Add --resume to continue it, or choose another --output." % latest_path)
        resume_state = torch_load(latest_path, map_location="cpu")
        cfg = config_from_json(resume_state["config_json"])
        if args.epochs is not None and args.epochs != cfg["epochs"]:
            print("[resume] changing the number of epochs %d -> %d" % (cfg["epochs"], args.epochs))
            cfg["epochs"] = args.epochs
    else:
        cfg = build_config(args, index)
    save_json(cfg, os.path.join(fold_dir, "config.json"))

    set_seed(int(cfg["seed"]) + zlib.crc32(str(args.fold).encode("utf-8")) % 1000)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        capability = torch.cuda.get_device_capability(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        capability, gpu_name = (0, 0), "CPU"
    amp_setting = cfg["amp"]
    use_amp = device.type == "cuda" and (amp_setting == "on" or (amp_setting == "auto" and capability[0] >= 7))

    policy = TrainingMemoryPolicy(cfg["batch_size"], accumulate=args.accumulate, checkpointing=args.grad_checkpointing,
                                  max_wait_minutes=args.oom_max_wait)
    model = build_network(cfg)
    model = retry_on_oom(lambda: model.to(device), "moving the network to %s" % device, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"], nesterov=True,
                                weight_decay=cfg["weight_decay"])
    scaler = make_grad_scaler(use_amp)
    start_epoch, ema, best_ema, rows = 0, None, -1.0, []
    if resume_state is not None:
        model.load_state_dict(strip_module_prefix(resume_state["model"]))
        optimizer.load_state_dict(resume_state["optimizer"])
        if resume_state.get("scaler"):
            scaler.load_state_dict(resume_state["scaler"])
        policy.load_state_dict(resume_state.get("memory_policy"))
        start_epoch = int(resume_state["epoch"])
        ema = resume_state.get("ema")
        best_ema = float(resume_state.get("best_ema", -1.0))
        rows = list(resume_state.get("log", []))
        print("[resume] continuing from epoch %d" % start_epoch)
        del resume_state
    policy.apply(model)
    net = model
    if args.multi_gpu and torch.cuda.device_count() > 1:
        net = torch.nn.DataParallel(model)

    print("=" * 78)
    print("fold %s | %d train / %d val cases | device %s (cc %d.%d) | AMP %s | GPUs used %d" % (
        args.fold, len(train_ids), len(val_ids), gpu_name, capability[0], capability[1], use_amp,
        torch.cuda.device_count() if net is not model else 1))
    print(describe_network(cfg))
    print("patch %s at %s mm | batch %d | %d epochs x %d iterations | lr %.4g" % (
        cfg["patch_size"], cfg["target_spacing"], cfg["batch_size"], cfg["epochs"], cfg["iters_per_epoch"], cfg["lr"]))
    print("memory: %s | PYTORCH_CUDA_ALLOC_CONF=%s" % (policy.describe(), os.environ.get("PYTORCH_CUDA_ALLOC_CONF")))
    if device.type == "cuda":
        print(describe_gpu_memory(device))
    print("=" * 78, flush=True)

    loader_kwargs = dict(batch_size=cfg["batch_size"], shuffle=False, pin_memory=device.type == "cuda",
                         drop_last=True, worker_init_fn=worker_init_fn)
    train_ds = PatchDataset(PreprocessedCases(args.preprocessed, train_ids), cfg,
                            cfg["iters_per_epoch"] * cfg["batch_size"], train=True, seed=int(cfg["seed"]))
    workers = max(0, args.workers)
    train_loader = DataLoader(train_ds, num_workers=workers, persistent_workers=workers > 0,
                              **({"prefetch_factor": 4} if workers > 0 else {}), **loader_kwargs)
    val_loader = None
    if val_ids:
        val_ds = PatchDataset(PreprocessedCases(args.preprocessed, val_ids), cfg,
                              cfg["val_iters"] * cfg["batch_size"], train=False, seed=int(cfg["seed"]) + 1, fixed=True)
        val_workers = min(4, workers)
        val_loader = DataLoader(val_ds, num_workers=val_workers, persistent_workers=val_workers > 0, **loader_kwargs)

    ds_scales = deep_supervision_scales(cfg)
    base_loss = RegionDiceBCELoss()
    if cfg["deep_supervision"]:
        criterion = DeepSupervisionLoss(base_loss, deep_supervision_weights(len(ds_scales)))
    else:
        criterion = base_loss

    csv_path = os.path.join(fold_dir, "training_log.csv")
    session_start = time.time()
    epochs_done_this_session = 0
    try:
        for epoch in range(start_epoch, cfg["epochs"]):
            t0 = time.time()
            policy.start_epoch(model)
            lr = cfg["lr"] * (1 - epoch / cfg["epochs"]) ** 0.9
            for group in optimizer.param_groups:
                group["lr"] = lr
            train_loss = train_one_epoch(net, model, train_loader, optimizer, scaler, criterion, ds_scales, device,
                                         use_amp, cfg["grad_clip"], cfg["deep_supervision"], policy)
            row = {"epoch": epoch + 1, "lr": round(lr, 6), "train_loss": round(train_loss, 5), "val_loss": "",
                   "dice_liver": "", "dice_tumour": "", "dice_mean": "", "ema_dice": ""}
            improved = False
            if val_loader is not None:
                val_loss, dice = validate(net, val_loader, base_loss, device, use_amp, len(cfg["regions"]))
                mean_dice = float(np.nanmean(dice)) if not all(np.isnan(dice)) else float("nan")
                if not np.isnan(mean_dice):
                    ema = mean_dice if ema is None else 0.9 * ema + 0.1 * mean_dice
                row.update(val_loss=round(val_loss, 5), dice_liver=round(dice[0], 4), dice_tumour=round(dice[1], 4),
                           dice_mean=round(mean_dice, 4), ema_dice=round(ema, 4) if ema is not None else "")
                if ema is not None and ema > best_ema:
                    best_ema = float(ema)
                    improved = True
            policy.end_epoch()
            epoch_seconds = time.time() - t0
            row.update(micro_batch=policy.micro_batch_size, checkpointing=int(policy.checkpointing),
                       oom=policy.epoch_oom, skipped=policy.epoch_skipped)
            row["epoch_seconds"] = round(epoch_seconds, 1)
            row["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
            rows.append(row)

            atomic_torch_save(make_checkpoint(model, optimizer, scaler, policy, cfg, epoch + 1, ema, best_ema, rows,
                                              args.fold, train_ids, val_ids), latest_path)
            if improved:
                atomic_torch_save(make_checkpoint(model, optimizer, scaler, policy, cfg, epoch + 1, ema, best_ema,
                                                  rows, args.fold, train_ids, val_ids, full=False),
                                  os.path.join(fold_dir, "checkpoint_best.pt"))
            append_csv(csv_path, row)
            if (epoch + 1) % 5 == 0 or epoch + 1 == cfg["epochs"]:
                plot_progress(rows, os.path.join(fold_dir, "progress.png"))

            epochs_done_this_session += 1
            eta = (time.time() - session_start) / epochs_done_this_session * (cfg["epochs"] - epoch - 1)
            memory = ""
            if device.type == "cuda":
                memory = " | GPU mem %.1f GB" % (torch.cuda.max_memory_allocated(device) / 2 ** 30)
            mode = policy.short()
            if mode:
                memory += " | " + mode
            if policy.epoch_oom:
                memory += " | OOM %d, skipped %d" % (policy.epoch_oom, policy.epoch_skipped)
            print("epoch %4d/%d | lr %.5f | train %.4f | val %s | Dice liver %s tumour %s | EMA %s%s | %.0fs | ETA %s%s"
                  % (epoch + 1, cfg["epochs"], lr, train_loss, row["val_loss"], row["dice_liver"], row["dice_tumour"],
                     row["ema_dice"], " *" if improved else "", epoch_seconds, format_seconds(eta), memory),
                  flush=True)
    except OutOfMemoryAbort as exc:
        print("[oom] STOP: %s" % exc, flush=True)
        if os.path.isfile(latest_path):
            print("[oom] the last finished epoch is saved in %s; --resume continues from there" % latest_path)
        print("[oom] if the GPU is free and this persists, start a new run (another --output) with smaller "
              "settings, e.g. --patch-size 48 160 160 or --base-features 12", flush=True)
        sys.exit(OOM_EXIT_CODE)

    atomic_torch_save(make_checkpoint(model, optimizer, scaler, policy, cfg, cfg["epochs"], ema, best_ema, rows,
                                      args.fold, train_ids, val_ids, full=False), final_path)
    print("[done] final weights: %s" % final_path, flush=True)

    # free everything the full-volume validation does not need
    del train_loader, val_loader, optimizer, scaler, net
    release_memory()
    if val_ids and not args.no_final_validation:
        raw_dir = args.raw or index.get("raw_dir")
        if raw_dir and os.path.isdir(os.path.join(raw_dir, "imagesTr")):
            try:
                run_final_validation(model, cfg, device, fold_dir, val_ids, raw_dir, args.metrics_dir,
                                     args.save_probabilities)
            except Exception as exc:  # never lose a finished training because of the evaluation
                print("[val] final validation failed: %r" % (exc,), flush=True)
        else:
            print("[val] raw images not found (use --raw); skipping full-volume validation", flush=True)


if __name__ == "__main__":
    main()
