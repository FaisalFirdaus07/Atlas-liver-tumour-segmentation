"""Evaluation helpers.

``official_metrics`` runs the challenge's own code (metric_calculation/ shipped
with the dataset: evaluator.py + metrics.py, needs MedPy, SimpleITK, pandas).
``quick_metrics`` only needs numpy/nibabel and is used as a fallback.
"""
from __future__ import annotations

import importlib
import os
import sys
import tempfile

import nibabel as nib
import numpy as np

from .utils import case_sort_key, save_json


def match_predictions(pred_dir: str, label_dir: str):
    """Pairs (prediction imXX.nii.gz, label lbXX.nii.gz) present in both folders."""
    pairs = []
    for name in sorted(os.listdir(pred_dir), key=case_sort_key):
        if not (name.startswith("im") and name.endswith(".nii.gz")):
            continue
        label = os.path.join(label_dir, "lb" + name[2:])
        if os.path.isfile(label):
            pairs.append((os.path.join(pred_dir, name), label))
    return pairs


def _dice(a, b):
    denom = a.sum() + b.sum()
    return float(2.0 * np.logical_and(a, b).sum() / denom) if denom > 0 else float("nan")


def quick_metrics(pairs):
    rows = []
    for pred_path, label_path in pairs:
        pred = np.asanyarray(nib.load(pred_path).dataobj)
        ref = np.asanyarray(nib.load(label_path).dataobj)
        if pred.shape != ref.shape:
            raise ValueError("shape mismatch %s vs %s" % (pred_path, label_path))
        liver_p, liver_r = pred > 0, ref > 0
        tum_p, tum_r = pred == 2, ref == 2
        tb_p = tum_p.sum() / max(1, liver_p.sum())
        tb_r = tum_r.sum() / max(1, liver_r.sum())
        rows.append({
            "case": os.path.basename(pred_path),
            "liver_dice": _dice(liver_p, liver_r),
            "tumour_dice": _dice(tum_p, tum_r),
            "tumour_burden_pred": float(tb_p),
            "tumour_burden_ref": float(tb_r),
        })
    summary = {
        "cases": len(rows),
        "liver_dice": float(np.nanmean([r["liver_dice"] for r in rows])) if rows else float("nan"),
        "tumour_dice": float(np.nanmean([r["tumour_dice"] for r in rows])) if rows else float("nan"),
        # the challenge script reports mean((tb_ref - tb_pred)^2), named "RMSE"
        "tumour_burden_mse": float(np.mean([(r["tumour_burden_ref"] - r["tumour_burden_pred"]) ** 2 for r in rows]))
        if rows else float("nan"),
    }
    return summary, rows


_STUB_SOURCE = '''import json


def save_json(obj, file, indent=4, sort_keys=True):
    with open(file, "w") as f:
        json.dump(obj, f, sort_keys=sort_keys, indent=indent, default=str)
'''


def _install_batchgenerators_stub():
    """evaluator.py only needs ``save_json`` from batchgenerators: provide a tiny
    stand-in package (on sys.path, so worker processes find it too)."""
    try:
        importlib.import_module("batchgenerators.utilities.file_and_folder_operations")
        return
    except ImportError:
        pass
    root = tempfile.mkdtemp(prefix="atlas_bg_stub_")
    package = os.path.join(root, "batchgenerators", "utilities")
    os.makedirs(package)
    for init in (os.path.join(root, "batchgenerators", "__init__.py"), os.path.join(package, "__init__.py")):
        open(init, "w").close()
    with open(os.path.join(package, "file_and_folder_operations.py"), "w") as f:
        f.write(_STUB_SOURCE)
    sys.path.insert(0, root)


def official_metrics(pairs, metrics_dir: str, num_threads: int = 8, json_output_file: str = None):
    """Run the ATLAS evaluator on ``pairs`` and return the 9 challenge metrics."""
    if not os.path.isfile(os.path.join(metrics_dir, "evaluator.py")):
        raise FileNotFoundError("evaluator.py not found in %s" % metrics_dir)
    _install_batchgenerators_stub()
    if metrics_dir not in sys.path:
        sys.path.insert(0, metrics_dir)
    from evaluator import aggregate_scores  # noqa: E402  (challenge code)

    scores = aggregate_scores(list(pairs), labels=[[1, 2], 2], json_output_file=json_output_file,
                              num_threads=num_threads)
    mean = scores["mean"]
    return {
        "Liver Dice (%)": round(mean["[1, 2]"]["Dice"] * 100, 2),
        "Liver Surface Dice (%)": round(mean["[1, 2]"]["Surface Dice"] * 100, 2),
        "Liver ASD (mm)": round(mean["[1, 2]"]["Avg. Symmetric Surface Distance"], 2),
        "Liver Hausdorff Distance (mm)": round(mean["[1, 2]"]["Hausdorff Distance"], 2),
        "Tumor Dice (%)": round(mean["2"]["Dice"] * 100, 2),
        "Tumor Surface Dice (%)": round(mean["2"]["Surface Dice"] * 100, 2),
        "Tumor ASD (mm)": round(mean["2"]["Avg. Symmetric Surface Distance"], 2),
        "Tumor Hausdorff Distance (mm)": round(mean["2"]["Hausdorff Distance"], 2),
        "RMSE on Tumor Burden (%)": round(mean["RMSE on Tumor Burden"] * 100, 3),
    }


def evaluate_folder(pred_dir: str, label_dir: str, metrics_dir: str = None, out_dir: str = None, num_threads: int = 8):
    pairs = match_predictions(pred_dir, label_dir)
    if not pairs:
        raise RuntimeError("no imXX.nii.gz in %s with a matching lbXX.nii.gz in %s" % (pred_dir, label_dir))
    out_dir = out_dir or pred_dir
    os.makedirs(out_dir, exist_ok=True)
    summary, rows = quick_metrics(pairs)
    result = {"quick": summary, "per_case": rows}
    print("[eval] %d cases | liver Dice %.4f | tumour Dice %.4f | tumour burden MSE %.5f" % (
        summary["cases"], summary["liver_dice"], summary["tumour_dice"], summary["tumour_burden_mse"]), flush=True)
    if metrics_dir:
        try:
            official = official_metrics(pairs, metrics_dir, num_threads,
                                        json_output_file=os.path.join(out_dir, "official_metrics_per_case.json"))
            result["official"] = official
            print("[eval] official ATLAS metrics:", flush=True)
            for key, value in official.items():
                print("    %-32s %s" % (key, value), flush=True)
        except Exception as exc:  # missing MedPy / SimpleITK etc.
            result["official_error"] = repr(exc)
            print("[eval] official metrics unavailable: %r" % (exc,), flush=True)
    save_json(result, os.path.join(out_dir, "metrics_summary.json"))
    return result
