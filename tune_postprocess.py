#!/usr/bin/env python3
"""Tune the post-processing on a validation fold and estimate honestly what it gains.

Steps
  1. GPU, once: full-volume probabilities of every validation case for each
     checkpoint (sliding window + mirroring TTA, exactly like the Docker image),
     cached as cropped float16 .npz files. A second run reuses the cache.
  2. CPU: grid search over the liver threshold, the tumour threshold and the
     minimum tumour component size, for each checkpoint and for their ensemble.
     The fast path re-implements atlas_seg/postprocess.py and is checked against
     the real function on every case.
  3. Honest estimate: the choice of the parameters is repeated with
     leave-one-case-out (choose on n-1 cases, score the held-out case), so the
     gain is not inflated by tuning and scoring on the same cases. The selection
     uses the objective averaged over neighbouring tumour thresholds, which
     prefers a stable plateau to a lucky peak. The tuned setting is recommended
     only when this estimate beats the default setting by --min-gain.
  4. The default and the recommended setting are written as NIfTI files and
     scored with the official ATLAS evaluator (9 metrics).

Outputs in --out (default experiments/unet3d_regions/fold_<fold>/tuning/):
  report.md                     summary for the technical report
  recommended_postprocess.json  read by server/export_tuned.sh
  grid_summary.csv              mean metrics of every setting
  grid_per_case.csv             metrics of every setting on every case
  leave_one_out.csv             held-out choice and score for every case
  official_metrics.json         official metrics of the default and tuned settings
  tuning_curve.png              Dice against the tumour threshold
  predictions/<setting>/        NIfTI predictions scored by the official evaluator
  cache/<checkpoint>_tta<axes>/ cached probabilities

Examples (on the GPU node, inside the .venv; server/tune.sh runs this in the background):
    python tune_postprocess.py --fold temporal
    python tune_postprocess.py --fold temporal --tta-axes 0 1 2 --out experiments/unet3d_regions/fold_temporal/tuning_tta012
Apply the result to the submission model with:  bash server/export_tuned.sh
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import ndimage

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from atlas_seg.io_utils import load_nifti_zyx, save_segmentation  # noqa: E402
from atlas_seg.postprocess import largest_component, postprocess  # noqa: E402
from atlas_seg.utils import case_sort_key, load_json, save_json  # noqa: E402

_FULL_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
# Voxels whose probabilities stay below this value in both channels are not cached.
# Every threshold of the grid must be clearly above it (checked in main).
CROP_FLOOR = 0.02
MIN_GRID_THRESHOLD = 0.05
DEFAULT_TUMOUR_THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]  # 0.10 ... 0.70


# ----------------------------------------------------------------------------- arguments
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = os.path.join(PROJECT_DIR, "data", "atlas-train-dataset-1.0.1")
    ap.add_argument("--fold", default="temporal", help="fold with validation cases (0..4 or temporal)")
    ap.add_argument("--exp-dir", default=os.path.join(PROJECT_DIR, "experiments", "unet3d_regions"))
    ap.add_argument("--preprocessed", default=os.path.join(PROJECT_DIR, "data", "preprocessed"),
                    help="folder with splits.json")
    ap.add_argument("--raw", default=os.path.join(data, "train"), help="folder with imagesTr/ and labelsTr/")
    ap.add_argument("--metrics-dir", default=os.path.join(data, "metric_calculation"))
    ap.add_argument("--checkpoints", nargs="+", default=["final", "best"],
                    help="names in the fold folder (final -> checkpoint_final.pt) or paths. The FIRST one is the "
                         "kind of model that is deployed (fold 'all' only has checkpoint_final.pt)")
    ap.add_argument("--no-ensemble", action="store_true", help="do not evaluate the average of the checkpoints")
    ap.add_argument("--out", default=None, help="output folder (default <fold dir>/tuning)")
    ap.add_argument("--device", default="auto", help="auto, cuda, cuda:N or cpu")
    ap.add_argument("--tta-axes", type=int, nargs="*", default=None,
                    help="mirror TTA axes (default: the checkpoint's setting, usually 1 2)")
    ap.add_argument("--liver-thresholds", type=float, nargs="+", default=[0.4, 0.5, 0.6])
    ap.add_argument("--tumour-thresholds", type=float, nargs="+", default=DEFAULT_TUMOUR_THRESHOLDS)
    ap.add_argument("--min-tumour-mm3", type=float, nargs="+", default=[0, 50, 100, 250, 500, 1000])
    ap.add_argument("--objective", choices=["mean_dice", "tumour_dice"], default="mean_dice",
                    help="mean_dice = (liver Dice + tumour Dice) / 2")
    ap.add_argument("--min-gain", type=float, default=0.005,
                    help="the tuned setting is recommended only if its leave-one-out objective beats the default "
                         "by at least this much (0.005 = 0.5 Dice points)")
    ap.add_argument("--workers", type=int, default=4, help="CPU processes for the grid search")
    ap.add_argument("--threads", type=int, default=8, help="threads of the official evaluator")
    ap.add_argument("--skip-official", action="store_true", help="skip the official evaluator")
    ap.add_argument("--allow-leak", action="store_true",
                    help="accept checkpoints that were trained on validation cases (scores are then meaningless)")
    ap.add_argument("--cases", nargs="*", default=None, help="only these validation cases (debugging)")
    return ap.parse_args()


def r4(x):
    return round(float(x), 4)


def setting_name(key):
    set_name, tl, tt, mm = key
    return "%s__liver%.2f_tumour%.2f_min%g" % (set_name, tl, tt, mm)


# --------------------------------------------------------------------- 1. probabilities
def save_cropped_probabilities(probs, spacing, path):
    mask = probs.max(axis=0) >= CROP_FLOOR
    if mask.any():
        bbox = []
        for axis in range(3):
            other = tuple(a for a in range(3) if a != axis)
            idx = np.where(mask.any(axis=other))[0]
            bbox.append([int(idx[0]), int(idx[-1]) + 1])
    else:
        bbox = [[0, int(s)] for s in mask.shape]
    box = tuple(slice(lo, hi) for lo, hi in bbox)
    crop = np.ascontiguousarray(probs[(slice(None),) + box], dtype=np.float16)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, probs=crop, bbox=np.asarray(bbox, dtype=np.int64),
                            shape=np.asarray(mask.shape, dtype=np.int64),
                            spacing=np.asarray(spacing, dtype=np.float64))
    os.replace(tmp, path)


def resolve_checkpoints(items, fold_dir):
    out = []
    for item in items:
        if os.path.isfile(item):
            name = os.path.splitext(os.path.basename(item))[0].replace("checkpoint_", "")
            path = item
        else:
            name = item
            path = os.path.join(fold_dir, "checkpoint_%s.pt" % item)
        if not os.path.isfile(path):
            sys.exit("ERROR: checkpoint not found: %s" % path)
        if name in [n for n, _ in out]:
            sys.exit("ERROR: two checkpoints are called '%s'" % name)
        out.append((name, path))
    return out


def run_inference(checkpoints, val_ids, image_dir, cache_root, device_arg, tta_arg, allow_leak):
    """Cache the probabilities of every checkpoint; returns ({name: cache dir}, config, {name: info})."""
    import torch
    from atlas_seg.inference import Predictor, load_models
    from atlas_seg.memory import is_oom_error, oom_message, release_memory
    from atlas_seg.utils import torch_load

    device = device_arg
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[tune] WARNING: no GPU, inference on the CPU takes about 1-3 min per case and model", flush=True)

    cache_dirs, infos, base_cfg = {}, {}, None
    for name, path in checkpoints:
        state = torch_load(path, map_location="cpu", weights_only=False)
        train_ids = state.get("train_ids") if isinstance(state, dict) else None
        epoch = state.get("epoch") if isinstance(state, dict) else None
        del state
        if train_ids is None:
            print("[tune] WARNING: %s does not list its training cases; cannot check for leakage" % path, flush=True)
        else:
            overlap = sorted(set(train_ids) & set(val_ids), key=case_sort_key)
            if overlap:
                message = "%s was trained on %d validation cases (%s)" % (path, len(overlap), ", ".join(overlap[:5]))
                if not allow_leak:
                    sys.exit("ERROR: %s. Its scores would be meaningless (fold 'all' cannot be tuned). "
                             "Use --allow-leak only for debugging." % message)
                print("[tune] WARNING: " + message, flush=True)

        models, cfg = load_models(path, device=device)
        tta = list(cfg["inference"]["tta_axes"] if tta_arg is None else tta_arg)
        key = "%s_tta%s" % (name, "".join(str(a) for a in tta) or "none")
        cache_dir = os.path.join(cache_root, key)
        os.makedirs(cache_dir, exist_ok=True)
        info = {"checkpoint": os.path.abspath(path), "size": os.path.getsize(path),
                "mtime": int(os.path.getmtime(path)), "epoch": epoch, "tta_axes": tta,
                "step": cfg["inference"]["step"], "crop_floor": CROP_FLOOR}
        info_path = os.path.join(cache_dir, "cache_info.json")
        if os.path.isfile(info_path):
            old = load_json(info_path)
            if {k: old.get(k) for k in info} != info:
                sys.exit("ERROR: %s was made from another checkpoint or other settings.\n"
                         "       Choose another --out (the cache is never overwritten)." % cache_dir)
        else:
            save_json(info, info_path)

        todo = [c for c in val_ids if not os.path.isfile(os.path.join(cache_dir, c + ".npz"))]
        print("[tune] %s (epoch %s, TTA axes %s): %d of %d cases to predict on %s" % (
            name, epoch, tta, len(todo), len(val_ids), device), flush=True)
        predictor = Predictor(models, cfg, device=device, tta_axes=tta)
        for i, cid in enumerate(todo):
            t0 = time.time()
            image, spacing, _ = load_nifti_zyx(os.path.join(image_dir, cid + ".nii.gz"))
            probs = None
            try:
                probs = predictor.predict_probabilities(image, spacing)
            except (RuntimeError, MemoryError) as exc:
                if not is_oom_error(exc):
                    raise
                print("  [oom] %s: %s -> retrying in low-memory mode" % (cid, oom_message(exc)), flush=True)
            if probs is None:
                release_memory()
                predictor.low_memory = True
                try:
                    probs = predictor.predict_probabilities(image, spacing)
                finally:
                    predictor.low_memory = False
            save_cropped_probabilities(probs, spacing, os.path.join(cache_dir, cid + ".npz"))
            del probs, image
            print("  [%d/%d] %s cached (%.0fs)" % (i + 1, len(todo), cid, time.time() - t0), flush=True)
        del predictor, models
        release_memory()
        cache_dirs[name] = cache_dir
        infos[name] = info
        if base_cfg is None:
            base_cfg = cfg
    return cache_dirs, base_cfg, infos


# ----------------------------------------------------------------------- 2. grid search
def load_case_probs(cache_dirs, cid):
    """Average the cached probabilities of one or several models on the union of their crops."""
    items = []
    for d in cache_dirs:
        with np.load(os.path.join(d, cid + ".npz")) as z:
            items.append((z["probs"].astype(np.float32), z["bbox"].tolist(),
                          tuple(int(s) for s in z["shape"]), z["spacing"].astype(np.float64)))
    shape, spacing = items[0][2], items[0][3]
    if any(it[2] != shape for it in items):
        raise ValueError("%s: cached shapes differ between models" % cid)
    lo = [min(it[1][a][0] for it in items) for a in range(3)]
    hi = [max(it[1][a][1] for it in items) for a in range(3)]
    acc = np.zeros((items[0][0].shape[0],) + tuple(hi[a] - lo[a] for a in range(3)), dtype=np.float32)
    for probs, bbox, _, _ in items:
        box = tuple(slice(bbox[a][0] - lo[a], bbox[a][1] - lo[a]) for a in range(3))
        acc[(slice(None),) + box] += probs
    if len(items) > 1:
        acc /= len(items)
    return acc, [[lo[a], hi[a]] for a in range(3)], shape, spacing


def _liver_fallback(p_liver):
    peak = float(p_liver.max())
    liver = p_liver >= 0.5 * peak if peak > 0 else np.zeros(p_liver.shape, dtype=bool)
    if not liver.any():
        liver[tuple(np.unravel_index(int(np.argmax(p_liver)), liver.shape))] = True
    return liver


def _tumour_fallback(p_tumour, liver):
    candidate = np.where(liver, p_tumour, 0.0)
    peak = float(candidate.max())
    if peak > 0:
        return largest_component(candidate >= 0.5 * peak)
    return np.zeros(liver.shape, dtype=bool)


def _dice(inter, a, b):
    return 2.0 * inter / (a + b) if (a + b) > 0 else float("nan")


def sweep_case(task):
    """All settings of the grid on one case and one model set (mirrors atlas_seg.postprocess)."""
    cid, set_name, cache_dirs, label_path, grid, params, check_keys = task
    t0 = time.time()
    probs, bbox, shape, spacing = load_case_probs(cache_dirs, cid)
    label, _, _ = load_nifti_zyx(label_path, is_label=True)
    if tuple(label.shape) != tuple(shape):
        raise ValueError("%s: label shape %s != image shape %s" % (cid, label.shape, shape))
    box = tuple(slice(lo, hi) for lo, hi in bbox)
    ref_liver_total = int((label > 0).sum())
    ref_tumour_total = int((label == 2).sum())
    lab = label[box]
    del label
    ref_liver, ref_tumour = lab > 0, lab == 2
    voxel_mm3 = float(np.prod(spacing))
    burden_ref = ref_tumour_total / max(1, ref_liver_total)

    rows, counts = [], {}
    for tt in grid["tumour"]:
        tumour_raw = probs[1] >= tt
        for tl in grid["liver"]:
            liver = (probs[0] >= tl) | tumour_raw
            if not liver.any():
                liver = _liver_fallback(probs[0])
            if params.get("keep_largest_liver", True):
                liver = largest_component(liver)
            if params.get("fill_liver_holes", False):
                liver = ndimage.binary_fill_holes(liver)
            tumour = tumour_raw & liver if params.get("tumour_inside_liver", True) else tumour_raw
            labels, n = ndimage.label(tumour, structure=_FULL_CONNECTIVITY)
            sizes = np.bincount(labels.ravel(), minlength=n + 1) if n else None
            for mm in grid["min_mm3"]:
                min_vox = int(np.ceil(mm / voxel_mm3)) if mm > 0 else 0
                if n and min_vox > 1:
                    keep = sizes >= min_vox
                    keep[0] = False
                    t = keep[labels]
                else:
                    t = tumour
                if params.get("ensure_tumour", True) and not t.any():
                    t = _tumour_fallback(probs[1], liver)
                region = liver | t
                region_sum, t_sum = int(region.sum()), int(t.sum())
                region_inter, t_inter = int((region & ref_liver).sum()), int((t & ref_tumour).sum())
                key = (set_name, tl, tt, mm)
                counts[key] = (region_sum, region_inter, t_sum, t_inter)
                rows.append({
                    "set": set_name, "liver_thr": tl, "tumour_thr": tt, "min_tumour_mm3": mm, "case": cid,
                    "liver_dice": _dice(region_inter, region_sum, ref_liver_total),
                    "tumour_dice": _dice(t_inter, t_sum, ref_tumour_total),
                    "burden_pred": t_sum / max(1, region_sum), "burden_ref": burden_ref,
                })

    # self-check: the real post-processing must give exactly the same voxels
    for key in check_keys:
        _, tl, tt, mm = key
        seg = postprocess(probs, spacing, dict(params, thresholds=[tl, tt], min_tumour_mm3=mm))
        region, t = seg > 0, seg == 2
        real = (int(region.sum()), int((region & ref_liver).sum()), int(t.sum()), int((t & ref_tumour).sum()))
        if real != counts[key]:
            raise AssertionError("%s %s: fast path %s != postprocess %s" % (cid, setting_name(key), counts[key], real))
    return rows, time.time() - t0


# ------------------------------------------------------------------- 3. selection
def aggregate(per_case, keys, cases, objective):
    out = {}
    for key in keys:
        rs = [per_case[key][c] for c in cases]
        ld = float(np.nanmean([r["liver_dice"] for r in rs]))
        td = float(np.nanmean([r["tumour_dice"] for r in rs]))
        mse = float(np.mean([(r["burden_ref"] - r["burden_pred"]) ** 2 for r in rs]))
        obj = td if objective == "tumour_dice" else 0.5 * (ld + td)
        out[key] = {"liver_dice": ld, "tumour_dice": td, "burden_mse": mse, "objective": obj}
    return out


def add_smoothing(agg, tumour_grid):
    """Objective averaged over the neighbouring tumour thresholds (same liver threshold and size)."""
    index = {t: i for i, t in enumerate(tumour_grid)}
    for key, m in agg.items():
        s, tl, tt, mm = key
        i = index[tt]
        near = [tumour_grid[j] for j in (i - 1, i, i + 1) if 0 <= j < len(tumour_grid)]
        m["objective_smoothed"] = float(np.mean([agg[(s, tl, t, mm)]["objective"] for t in near]))
    return agg


def select(agg, baseline_key):
    """Best smoothed objective; ties go to the setting closest to the default."""
    _, btl, btt, bmm = baseline_key

    def rank(key):
        m = agg[key]
        _, tl, tt, mm = key
        return (round(m["objective_smoothed"], 6), round(m["objective"], 6),
                -(abs(tl - btl) + abs(tt - btt)), -abs(mm - bmm))
    return max(agg, key=rank)


def leave_one_out(per_case, keys, cases, objective, tumour_grid, baseline_key):
    rows = []
    for c in cases:
        others = [x for x in cases if x != c]
        agg = add_smoothing(aggregate(per_case, keys, others, objective), tumour_grid)
        key = select(agg, baseline_key)
        r = per_case[key][c]
        b = per_case[baseline_key][c]
        rows.append({"case": c, "chosen": setting_name(key), "liver_thr": key[1], "tumour_thr": key[2],
                     "min_tumour_mm3": key[3], "liver_dice": r["liver_dice"], "tumour_dice": r["tumour_dice"],
                     "burden_pred": r["burden_pred"], "burden_ref": r["burden_ref"],
                     "baseline_liver_dice": b["liver_dice"], "baseline_tumour_dice": b["tumour_dice"]})
    ld = float(np.nanmean([r["liver_dice"] for r in rows]))
    td = float(np.nanmean([r["tumour_dice"] for r in rows]))
    mse = float(np.mean([(r["burden_ref"] - r["burden_pred"]) ** 2 for r in rows]))
    obj = td if objective == "tumour_dice" else 0.5 * (ld + td)
    summary = {"liver_dice": ld, "tumour_dice": td, "burden_mse": mse, "objective": obj,
               "tumour_better": sum(r["tumour_dice"] > r["baseline_tumour_dice"] + 1e-9 for r in rows),
               "tumour_worse": sum(r["tumour_dice"] < r["baseline_tumour_dice"] - 1e-9 for r in rows)}
    return rows, summary


# ------------------------------------------------------------- 4. official evaluation
def write_prediction(task):
    cid, cache_dirs, image_path, out_path, params = task
    if os.path.isfile(out_path):
        return out_path
    probs, bbox, shape, spacing = load_case_probs(cache_dirs, cid)
    seg_crop = postprocess(probs, spacing, params)
    seg = np.zeros(shape, dtype=np.uint8)
    seg[tuple(slice(lo, hi) for lo, hi in bbox)] = seg_crop
    _, _, meta = load_nifti_zyx(image_path)
    tmp = out_path[: -len(".nii.gz")] + ".tmp.nii.gz"
    save_segmentation(seg, meta, tmp)
    os.replace(tmp, out_path)
    return out_path


def official_for_setting(key, cache_dirs, val_ids, image_dir, label_dir, pred_root, params, pool, metrics_dir, threads):
    from atlas_seg.evaluation import official_metrics, quick_metrics
    _, tl, tt, mm = key
    folder = os.path.join(pred_root, setting_name(key))
    os.makedirs(folder, exist_ok=True)
    p = dict(params, thresholds=[tl, tt], min_tumour_mm3=mm)
    tasks = [(c, cache_dirs, os.path.join(image_dir, c + ".nii.gz"), os.path.join(folder, c + ".nii.gz"), p)
             for c in val_ids]
    pool.map(write_prediction, tasks)
    pairs = [(os.path.join(folder, c + ".nii.gz"), os.path.join(label_dir, "lb" + c[2:] + ".nii.gz")) for c in val_ids]
    quick, _ = quick_metrics(pairs)
    result = {"folder": folder, "quick": quick}
    if metrics_dir:
        try:
            result["official"] = official_metrics(pairs, metrics_dir, threads,
                                                  json_output_file=os.path.join(folder, "official_per_case.json"))
        except Exception as exc:  # MedPy / SimpleITK missing
            result["official_error"] = repr(exc)
    return result


# --------------------------------------------------------------------------- outputs
def write_csv(path, rows, fields):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (r4(v) if isinstance(v, float) and k not in ("burden_pred", "burden_ref") else v)
                        for k, v in r.items()})
    os.replace(tmp, path)


def plot_curves(path, agg_all, sets, chosen, baseline_key, tumour_grid):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for s in sets:
        _, tl, _, mm = chosen[s]
        ys_t = [agg_all[(s, tl, t, mm)]["tumour_dice"] for t in tumour_grid]
        ys_l = [agg_all[(s, tl, t, mm)]["liver_dice"] for t in tumour_grid]
        label = "%s (liver thr %.2f, min %g mm3)" % (s, tl, mm)
        axes[0].plot(tumour_grid, ys_t, marker="o", label=label)
        axes[1].plot(tumour_grid, ys_l, marker="o", label=label)
    _, _, btt, _ = baseline_key
    for ax, title in zip(axes, ["Tumour Dice", "Liver Dice"]):
        ax.axvline(btt, color="grey", linestyle=":", label="default tumour threshold")
        ax.set_xlabel("tumour threshold")
        ax.set_ylabel("mean %s (validation)" % title)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def pct(x):
    return "%.2f" % (100.0 * x) if x == x else "n/a"


def write_report(path, ctx):
    L = []
    a = L.append
    a("# Post-processing tuning, fold `%s`" % ctx["fold"])
    a("")
    a("Created %s. %d validation cases. Objective: `%s`. Grid: liver threshold %s, tumour threshold %s, "
      "minimum tumour size %s mm3 (%d settings per model set)." % (
          ctx["created"], len(ctx["cases"]), ctx["objective"], ctx["grid"]["liver"], ctx["grid"]["tumour"],
          ctx["grid"]["min_mm3"], ctx["n_settings"]))
    a("")
    a("Checkpoints: " + "; ".join("`%s` epoch %s, TTA axes %s" % (n, i["epoch"], i["tta_axes"])
                                  for n, i in ctx["infos"].items()) + ".")
    a("")
    a("## Decision")
    a("")
    for line in ctx["decision_lines"]:
        a(line)
    a("")
    a("## Mean metrics (quick evaluation, %)")
    a("")
    if ctx.get("original"):
        o = ctx["original"]
        a("Sanity check: the validation run at the end of training gave liver Dice %s and tumour Dice %s; the "
          "`default` row of `%s` below must match it up to float16 rounding of the cached probabilities." % (
              pct(o["liver_dice"]), pct(o["tumour_dice"]), ctx["original_set"]))
        a("")
    a("| Model set | Setting | Liver Dice | Tumour Dice | Tumour burden MSE (x100) |")
    a("| --- | --- | ---: | ---: | ---: |")
    for s in ctx["sets"]:
        for label, m in ctx["table"][s]:
            a("| %s | %s | %s | %s | %.3f |" % (s, label, pct(m["liver_dice"]), pct(m["tumour_dice"]),
                                                100 * m["burden_mse"]))
    a("")
    a("*Leave-one-out* is the honest estimate: each case is scored with the setting chosen on the other cases. "
      "*Tuned, same cases* chooses and scores on the same cases and is optimistic.")
    a("")
    if ctx["official"]:
        a("## Official ATLAS metrics")
        a("")
        names = list(ctx["official"].keys())
        metric_names = None
        for n in names:
            if "official" in ctx["official"][n]:
                metric_names = list(ctx["official"][n]["official"].keys())
                break
        if metric_names:
            a("| Metric | " + " | ".join("`%s`" % n for n in names) + " |")
            a("| --- |" + " ---: |" * len(names))
            for m in metric_names:
                a("| %s | %s |" % (m, " | ".join(str(ctx["official"][n].get("official", {}).get(m, "n/a"))
                                                 for n in names)))
        for n in names:
            if "official_error" in ctx["official"][n]:
                a("")
                a("Official evaluator failed for `%s`: %s" % (n, ctx["official"][n]["official_error"]))
        a("")
    a("## Tumour Dice per case, deployed model set `%s` (%%)" % ctx["deploy_set"])
    a("")
    a("| Case | Default | Tuned (same cases) | Leave-one-out | Setting chosen without this case |")
    a("| --- | ---: | ---: | ---: | --- |")
    for r in ctx["per_case_table"]:
        a("| %s | %s | %s | %s | %s |" % (r["case"], pct(r["default"]), pct(r["tuned"]), pct(r["loo"]), r["chosen"]))
    a("")
    a("## Caveats")
    a("")
    a("- %d cases only: one case moves the mean tumour Dice by up to %.1f points." % (
        len(ctx["cases"]), 100.0 / max(1, len(ctx["cases"]))))
    a("- The thresholds are tuned on the `%s` model (trained without these cases) and then applied to the "
      "model of fold `all`, which was trained on all 60 cases. This transfer is usual practice but not measured."
      % ctx["deploy_set"])
    a("- The quick metrics follow the challenge definitions of Dice and tumour burden; distances "
      "(ASSD, Hausdorff, surface Dice) come only from the official evaluator.")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ------------------------------------------------------------------------------ main
def main():
    args = parse_args()
    t_start = time.time()
    fold_dir = os.path.join(args.exp_dir, "fold_%s" % args.fold)
    out_dir = os.path.abspath(args.out or os.path.join(fold_dir, "tuning"))
    image_dir, label_dir = os.path.join(args.raw, "imagesTr"), os.path.join(args.raw, "labelsTr")

    splits = load_json(os.path.join(args.preprocessed, "splits.json"))
    if str(args.fold) not in splits:
        sys.exit("ERROR: fold '%s' not in splits.json (available: %s)" % (args.fold, ", ".join(splits)))
    val_ids = sorted(splits[str(args.fold)]["val"], key=case_sort_key)
    if args.cases:
        unknown = sorted(set(args.cases) - set(val_ids))
        if unknown:
            sys.exit("ERROR: not validation cases of fold %s: %s" % (args.fold, ", ".join(unknown)))
        val_ids = [c for c in val_ids if c in set(args.cases)]
    if len(val_ids) < 2:
        sys.exit("ERROR: fold '%s' has %d validation cases; at least 2 are needed" % (args.fold, len(val_ids)))
    for c in val_ids:
        for p in (os.path.join(image_dir, c + ".nii.gz"), os.path.join(label_dir, "lb" + c[2:] + ".nii.gz")):
            if not os.path.isfile(p):
                sys.exit("ERROR: missing %s" % p)

    thresholds = list(args.liver_thresholds) + list(args.tumour_thresholds)
    if min(thresholds) < MIN_GRID_THRESHOLD or max(thresholds) >= 1.0:
        sys.exit("ERROR: thresholds must lie in [%.2f, 1)" % MIN_GRID_THRESHOLD)
    if min(args.min_tumour_mm3) < 0:
        sys.exit("ERROR: --min-tumour-mm3 must be >= 0")

    checkpoints = resolve_checkpoints(args.checkpoints, fold_dir)
    os.makedirs(out_dir, exist_ok=True)
    print("[tune] fold %s: %d validation cases -> %s" % (args.fold, len(val_ids), out_dir), flush=True)

    # 1. probabilities
    cache_dirs, cfg, infos = run_inference(checkpoints, val_ids, image_dir, os.path.join(out_dir, "cache"),
                                           args.device, args.tta_axes, args.allow_leak)
    params = dict(cfg["inference"])
    base_tl, base_tt = (r4(x) for x in params["thresholds"])
    base_mm = float(params.get("min_tumour_mm3", 0.0))
    grid = {
        "liver": sorted({r4(x) for x in args.liver_thresholds} | {base_tl}),
        "tumour": sorted({r4(x) for x in args.tumour_thresholds} | {base_tt}),
        "min_mm3": sorted({float(x) for x in args.min_tumour_mm3} | {base_mm}),
    }
    sets = [(name, [cache_dirs[name]]) for name, _ in checkpoints]
    if len(checkpoints) > 1 and not args.no_ensemble:
        sets.append(("+".join(n for n, _ in checkpoints), [cache_dirs[n] for n, _ in checkpoints]))
    set_names = [s for s, _ in sets]
    set_dirs = dict(sets)
    deploy_set = set_names[0]
    n_settings = len(grid["liver"]) * len(grid["tumour"]) * len(grid["min_mm3"])

    # 2. grid search
    print("[tune] grid search: %d settings x %d model sets x %d cases, %d workers" % (
        n_settings, len(sets), len(val_ids), args.workers), flush=True)
    tasks = []
    for s, dirs in sets:
        baseline = (s, base_tl, base_tt, base_mm)
        extra = (s, grid["liver"][-1], grid["tumour"][0], grid["min_mm3"][-1])
        checks = [baseline] if extra == baseline else [baseline, extra]
        for c in val_ids:
            tasks.append((c, s, dirs, os.path.join(label_dir, "lb" + c[2:] + ".nii.gz"), grid, params, checks))
    per_case_rows = []
    with Pool(max(1, args.workers)) as pool:
        done = 0
        for rows, seconds in pool.imap_unordered(sweep_case, tasks):
            done += 1
            per_case_rows.extend(rows)
            print("  [%d/%d] %s / %s (%.0fs)" % (done, len(tasks), rows[0]["set"], rows[0]["case"], seconds), flush=True)

        per_case = {}
        for r in per_case_rows:
            per_case.setdefault((r["set"], r["liver_thr"], r["tumour_thr"], r["min_tumour_mm3"]), {})[r["case"]] = r
        all_keys = sorted(per_case)
        agg_all = {}
        for s in set_names:
            keys = [k for k in all_keys if k[0] == s]
            agg_all.update(add_smoothing(aggregate(per_case, keys, val_ids, args.objective), grid["tumour"]))

        # 3. selection with an honest estimate
        results, chosen, loo_all, recommended = {}, {}, [], {}
        for s in set_names:
            keys = [k for k in all_keys if k[0] == s]
            baseline_key = (s, base_tl, base_tt, base_mm)
            best_key = select({k: agg_all[k] for k in keys}, baseline_key)
            loo_rows, loo_summary = leave_one_out(per_case, keys, val_ids, args.objective, grid["tumour"], baseline_key)
            for r in loo_rows:
                r["set"] = s
            loo_all.extend(loo_rows)
            gain = loo_summary["objective"] - agg_all[baseline_key]["objective"]
            use_tuned = best_key != baseline_key and gain >= args.min_gain
            chosen[s] = best_key
            recommended[s] = best_key if use_tuned else baseline_key
            results[s] = {"baseline_key": baseline_key, "best_key": best_key, "loo": loo_summary,
                          "loo_gain": gain, "use_tuned": use_tuned}
            print("[tune] %s: default tumour Dice %.4f | tuned %.4f (%s) | leave-one-out %.4f | %s" % (
                s, agg_all[baseline_key]["tumour_dice"], agg_all[best_key]["tumour_dice"], setting_name(best_key),
                loo_summary["tumour_dice"], "tuned setting recommended" if use_tuned else "keep the default"),
                flush=True)

        # 4. official metrics
        official = {}
        if not args.skip_official:
            to_score = []
            for s in set_names:
                for key in (results[s]["baseline_key"], results[s]["best_key"]):
                    if key not in to_score:
                        to_score.append(key)
            for key in to_score:
                print("[tune] official evaluation of %s" % setting_name(key), flush=True)
                official[setting_name(key)] = official_for_setting(
                    key, set_dirs[key[0]], val_ids, image_dir, label_dir, os.path.join(out_dir, "predictions"),
                    params, pool, args.metrics_dir, args.threads)
                o = official[setting_name(key)]
                if "official" in o:
                    print("    " + ", ".join("%s %s" % (k, v) for k, v in o["official"].items()), flush=True)
                q, m = o["quick"], agg_all[key]
                if abs(q["tumour_dice"] - m["tumour_dice"]) > 1e-6 or abs(q["liver_dice"] - m["liver_dice"]) > 1e-6:
                    raise AssertionError("written NIfTI files do not reproduce the grid metrics for %s" % setting_name(key))

    # outputs
    fields = ["set", "liver_thr", "tumour_thr", "min_tumour_mm3", "case", "liver_dice", "tumour_dice",
              "burden_pred", "burden_ref"]
    per_case_rows.sort(key=lambda r: (set_names.index(r["set"]), r["liver_thr"], r["tumour_thr"],
                                      r["min_tumour_mm3"], case_sort_key(r["case"])))
    write_csv(os.path.join(out_dir, "grid_per_case.csv"), per_case_rows, fields)
    summary_rows = [dict(set=k[0], liver_thr=k[1], tumour_thr=k[2], min_tumour_mm3=k[3], **agg_all[k])
                    for k in sorted(agg_all, key=lambda k: (set_names.index(k[0]), k[1:]))]
    write_csv(os.path.join(out_dir, "grid_summary.csv"), summary_rows,
              ["set", "liver_thr", "tumour_thr", "min_tumour_mm3", "liver_dice", "tumour_dice", "burden_mse",
               "objective", "objective_smoothed"])
    write_csv(os.path.join(out_dir, "leave_one_out.csv"), loo_all,
              ["set", "case", "chosen", "liver_thr", "tumour_thr", "min_tumour_mm3", "liver_dice", "tumour_dice",
               "baseline_liver_dice", "baseline_tumour_dice", "burden_pred", "burden_ref"])
    if official:
        save_json(official, os.path.join(out_dir, "official_metrics.json"))
    plotted = plot_curves(os.path.join(out_dir, "tuning_curve.png"), agg_all, set_names, chosen,
                          (deploy_set, base_tl, base_tt, base_mm), grid["tumour"])

    def metrics_of(key):
        m = agg_all[key]
        return {k: m[k] for k in ("liver_dice", "tumour_dice", "burden_mse", "objective")}

    rd = results[deploy_set]
    rec_key = recommended[deploy_set]
    rec = {
        "fold": str(args.fold),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "objective": args.objective,
        "deploy_set": deploy_set,
        "decision": "tuned" if rd["use_tuned"] else "keep_default",
        "inference": {"thresholds": [rec_key[1], rec_key[2]], "min_tumour_mm3": rec_key[3],
                      "tta_axes": infos[checkpoints[0][0]]["tta_axes"]},
        "default_inference": {"thresholds": [base_tl, base_tt], "min_tumour_mm3": base_mm,
                              "tta_axes": list(params["tta_axes"])},
        "validation": {
            "cases": len(val_ids),
            "default": metrics_of(rd["baseline_key"]),
            "tuned_same_cases": metrics_of(rd["best_key"]),
            "tuned_leave_one_out": rd["loo"],
            "official": {k: v.get("official") for k, v in official.items() if k.startswith(deploy_set + "__")},
        },
        "all_sets": {s: {"best": setting_name(results[s]["best_key"]), "default": metrics_of(results[s]["baseline_key"]),
                         "tuned_same_cases": metrics_of(results[s]["best_key"]),
                         "tuned_leave_one_out": results[s]["loo"], "use_tuned": results[s]["use_tuned"]}
                     for s in set_names},
    }
    save_json(rec, os.path.join(out_dir, "recommended_postprocess.json"))

    decision_lines = []
    for s in set_names:
        r = results[s]
        b, t = agg_all[r["baseline_key"]], agg_all[r["best_key"]]
        decision_lines.append(
            "- `%s`: best setting `%s`. Tumour Dice %s -> %s on the same cases, %s with leave-one-out "
            "(better on %d cases, worse on %d). %s" % (
                s, setting_name(r["best_key"]), pct(b["tumour_dice"]), pct(t["tumour_dice"]),
                pct(r["loo"]["tumour_dice"]), r["loo"]["tumour_better"], r["loo"]["tumour_worse"],
                "**Tuned setting recommended.**" if r["use_tuned"] else
                "**Keep the default**: the leave-one-out gain is below %.1f Dice points." % (100 * args.min_gain)))
    decision_lines.append("")
    decision_lines.append("Deployed model type: `%s`. Recommended for the submission: liver threshold %.2f, tumour "
                          "threshold %.2f, minimum tumour size %g mm3, TTA axes %s. Apply it with "
                          "`bash server/export_tuned.sh`." % (deploy_set, rec_key[1], rec_key[2], rec_key[3],
                                                              rec["inference"]["tta_axes"]))
    table = {}
    for s in set_names:
        r = results[s]
        table[s] = [("default %s" % setting_name(r["baseline_key"]).split("__")[1], agg_all[r["baseline_key"]]),
                    ("tuned, same cases %s" % setting_name(r["best_key"]).split("__")[1], agg_all[r["best_key"]]),
                    ("tuned, leave-one-out", r["loo"])]
    loo_by_case = {r["case"]: r for r in loo_all if r["set"] == deploy_set}
    per_case_table = [{"case": c, "default": per_case[rd["baseline_key"]][c]["tumour_dice"],
                       "tuned": per_case[rd["best_key"]][c]["tumour_dice"], "loo": loo_by_case[c]["tumour_dice"],
                       "chosen": loo_by_case[c]["chosen"].split("__")[1]} for c in val_ids]
    original, original_set = None, None
    summary_path = os.path.join(fold_dir, "validation", "metrics_summary.json")
    if "final" in set_names and os.path.isfile(summary_path) and not args.cases and args.tta_axes is None:
        original = load_json(summary_path).get("quick")
        original_set = "final"
    write_report(os.path.join(out_dir, "report.md"), {
        "original": original, "original_set": original_set,
        "fold": args.fold, "created": rec["created"], "cases": val_ids, "objective": args.objective, "grid": grid,
        "n_settings": n_settings, "infos": infos, "sets": set_names, "decision_lines": decision_lines,
        "table": table, "official": official, "deploy_set": deploy_set, "per_case_table": per_case_table})

    print("[tune] done in %.0f min -> %s" % ((time.time() - t_start) / 60, out_dir), flush=True)
    print("[tune] report: %s" % os.path.join(out_dir, "report.md"), flush=True)
    if plotted:
        print("[tune] curve:  %s" % os.path.join(out_dir, "tuning_curve.png"), flush=True)
    print("[tune] recommendation (%s): thresholds %s, min_tumour_mm3 %g -> bash server/export_tuned.sh" % (
        rec["decision"], rec["inference"]["thresholds"], rec["inference"]["min_tumour_mm3"]), flush=True)


if __name__ == "__main__":
    main()
