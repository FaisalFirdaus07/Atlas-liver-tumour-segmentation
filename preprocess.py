#!/usr/bin/env python3
"""Preprocess the ATLAS training set (CPU only, run it on the server).

For every case: reorient to LPS and (z, y, x), crop to the non-zero field of
view, z-score normalise (non-zero voxels, clipped to the 0.5-99.5 percentiles),
resample to the target spacing, and store .npy arrays plus the voxel locations
used to centre foreground patches. Also writes splits.json (5 random folds,
a temporal split and "all").

Example:
    python preprocess.py --raw data/atlas-train-dataset-1.0.1/train --out data/preprocessed --workers 8
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas_seg.config import PREPROCESSING_KEYS, get_default_config, preprocessing_signature  # noqa: E402
from atlas_seg.data import PREPROCESSED_INDEX, SPLITS_FILE, make_splits, sample_class_locations  # noqa: E402
from atlas_seg.io_utils import load_nifti_zyx  # noqa: E402
from atlas_seg.preprocessing import crop_to_bbox, nonzero_bbox, preprocess_image, resample_label  # noqa: E402
from atlas_seg.utils import case_sort_key, load_json, save_json  # noqa: E402


def list_cases(raw_dir):
    cases = []
    ds_json = os.path.join(raw_dir, "dataset.json")
    if os.path.isfile(ds_json):
        for entry in load_json(ds_json)["training"]:
            image = os.path.join(raw_dir, entry["image"])
            label = os.path.join(raw_dir, entry["label"])
            cases.append((os.path.basename(image)[: -len(".nii.gz")], image, label))
    else:
        for name in os.listdir(os.path.join(raw_dir, "imagesTr")):
            if name.startswith("im") and name.endswith(".nii.gz"):
                cid = name[: -len(".nii.gz")]
                cases.append((cid, os.path.join(raw_dir, "imagesTr", name),
                              os.path.join(raw_dir, "labelsTr", "lb" + cid[2:] + ".nii.gz")))
    return sorted(cases, key=lambda c: case_sort_key(c[0]))


def load_patient_info(raw_dir):
    path = os.path.join(raw_dir, "patient_info_train.json")
    if not os.path.isfile(path):
        return {}
    info = load_json(path)
    return {"im" + str(k): v for k, v in info.items()}


def output_files(out_dir, cid):
    return [os.path.join(out_dir, cid + suffix) for suffix in (".npy", "_seg.npy", "_locs.npz", ".json")]


def process_case(task):
    cid, image_path, label_path, out_dir, cfg, meta, overwrite = task
    import torch

    torch.set_num_threads(1)
    files = output_files(out_dir, cid)
    signature = preprocessing_signature(cfg)
    if not overwrite and all(os.path.isfile(f) for f in files):
        props = load_json(files[3])
        if props.get("signature") == signature:
            return cid, props, True

    t0 = time.time()
    image, spacing, _ = load_nifti_zyx(image_path)
    label, label_spacing, _ = load_nifti_zyx(label_path, is_label=True)
    if image.shape != label.shape:
        raise ValueError("%s: image %s and label %s shapes differ" % (cid, image.shape, label.shape))
    if not np.allclose(spacing, label_spacing, rtol=1e-3):
        print("[warn] %s: image/label spacing differ %s vs %s" % (cid, spacing, label_spacing), flush=True)

    bbox = nonzero_bbox(image)
    image_c = crop_to_bbox(image, bbox)
    label_c = crop_to_bbox(label, bbox)
    net_input, info = preprocess_image(image_c, spacing, cfg)
    seg = resample_label(label_c, info["shape"], cfg["regions"], cfg["region_labels"])
    rng = np.random.default_rng(zlib.crc32(cid.encode("utf-8")))
    locations = sample_class_locations(seg, rng)

    np.save(files[0], net_input.astype(np.float32))
    np.save(files[1], seg.astype(np.uint8))
    np.savez_compressed(files[2], **locations)
    props = {
        "id": cid,
        "signature": signature,
        "image": os.path.abspath(image_path),
        "label": os.path.abspath(label_path),
        "orig_shape": [int(s) for s in image.shape],
        "orig_spacing": [float(s) for s in spacing],
        "bbox": bbox,
        "shape": info["shape"],
        "spacing": [float(s) for s in cfg["target_spacing"]],
        "norm": info["norm"],
        "bg": info["bg"],
        "liver_voxels": int((label > 0).sum()),
        "tumour_voxels": int((label == 2).sum()),
        "meta": meta,
        "seconds": round(time.time() - t0, 1),
    }
    save_json(props, files[3])  # written last: marks the case as complete
    return cid, props, False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="train folder with dataset.json, imagesTr/ and labelsTr/")
    ap.add_argument("--out", required=True, help="output folder for the preprocessed data")
    ap.add_argument("--spacing", type=float, nargs=3, default=None, metavar=("Z", "Y", "X"),
                    help="target spacing in mm (default from atlas_seg/config.py)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true", help="recompute cases and splits that already exist")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--temporal-from-year", type=int, default=2019)
    ap.add_argument("--cases", nargs="*", default=None, help="only these case ids, e.g. im0 im1 (debugging)")
    args = ap.parse_args()

    cfg = get_default_config()
    if args.spacing:
        cfg["target_spacing"] = [float(s) for s in args.spacing]
    os.makedirs(args.out, exist_ok=True)

    index_path = os.path.join(args.out, PREPROCESSED_INDEX)
    if os.path.isfile(index_path) and not args.overwrite:
        old = load_json(index_path)
        if preprocessing_signature(old["config"]) != preprocessing_signature(cfg):
            sys.exit("ERROR: %s was made with other settings (%s). Use a new --out folder or --overwrite."
                     % (args.out, old["config"]))

    cases = list_cases(args.raw)
    if args.cases:
        wanted = set(args.cases)
        cases = [c for c in cases if c[0] in wanted]
    if not cases:
        sys.exit("ERROR: no cases found in %s" % args.raw)
    meta = load_patient_info(args.raw)
    tasks = [(cid, img, lab, args.out, cfg, meta.get(cid, {}), args.overwrite) for cid, img, lab in cases]

    print("[preprocess] %d cases -> %s (target spacing %s mm, %d workers)" % (
        len(tasks), args.out, cfg["target_spacing"], args.workers), flush=True)
    t0 = time.time()
    results = {}
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for cid, props, skipped in pool.imap_unordered(process_case, tasks):
                results[cid] = props
                print("  %-6s %s shape %s" % (cid, "skipped (up to date)" if skipped else "done in %5.1fs" % props["seconds"],
                                              props["shape"]), flush=True)
    else:
        for task in tasks:
            cid, props, skipped = process_case(task)
            results[cid] = props
            print("  %-6s %s shape %s" % (cid, "skipped (up to date)" if skipped else "done in %5.1fs" % props["seconds"],
                                          props["shape"]), flush=True)

    case_ids = sorted(results, key=case_sort_key)
    index = {
        "config": {k: cfg[k] for k in PREPROCESSING_KEYS},
        "raw_dir": os.path.abspath(args.raw),
        "cases": case_ids,
        "meta": {cid: results[cid].get("meta", {}) for cid in case_ids},
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_json(index, index_path)

    splits_path = os.path.join(args.out, SPLITS_FILE)
    if os.path.isfile(splits_path) and not args.overwrite:
        print("[preprocess] keeping existing %s" % splits_path, flush=True)
    else:
        splits = make_splits(case_ids, index["meta"], args.n_folds, args.seed, args.temporal_from_year)
        save_json(splits, splits_path)
        print("[preprocess] splits: " + ", ".join("%s (%d train / %d val)" % (k, len(v["train"]), len(v["val"]))
                                                  for k, v in splits.items()), flush=True)

    shapes = np.array([results[c]["shape"] for c in case_ids])
    print("[preprocess] resampled shape (z,y,x): median %s, min %s, max %s" % (
        np.median(shapes, 0).astype(int).tolist(), shapes.min(0).tolist(), shapes.max(0).tolist()))
    print("[preprocess] finished in %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
