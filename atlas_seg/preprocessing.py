"""Intensity normalisation, cropping and resampling.

The exact same functions are used to build the training data and at inference
time, which keeps both pipelines consistent.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def nonzero_bbox(image: np.ndarray, margin: int = 2):
    """Bounding box ``[[lo, hi], ...]`` of the non-zero voxels (zero = outside the FOV)."""
    mask = image != 0
    if not mask.any():
        return [[0, int(s)] for s in image.shape]
    bbox = []
    for axis in range(image.ndim):
        other = tuple(a for a in range(image.ndim) if a != axis)
        present = np.where(mask.any(axis=other))[0]
        lo = max(0, int(present[0]) - margin)
        hi = min(int(image.shape[axis]), int(present[-1]) + 1 + margin)
        bbox.append([lo, hi])
    return bbox


def crop_to_bbox(array: np.ndarray, bbox) -> np.ndarray:
    return array[tuple(slice(lo, hi) for lo, hi in bbox)]


def intensity_stats(image: np.ndarray, clip_percentiles=(0.5, 99.5), max_samples: int = 4_000_000) -> dict:
    values = image[image > 0]
    if values.size < 1000:
        values = image.ravel()
    if values.size > max_samples:
        values = values[:: int(np.ceil(values.size / max_samples))]
    values = values.astype(np.float64)
    lo, hi = np.percentile(values, clip_percentiles)
    if hi <= lo:
        hi = lo + 1.0
    clipped = np.clip(values, lo, hi)
    std = float(clipped.std())
    return {"lo": float(lo), "hi": float(hi), "mean": float(clipped.mean()), "std": max(std, 1e-6)}


def normalize(image: np.ndarray, stats: dict) -> np.ndarray:
    out = np.clip(image.astype(np.float32), stats["lo"], stats["hi"])
    out -= np.float32(stats["mean"])
    out /= np.float32(stats["std"])
    return out


def background_value(stats: dict) -> float:
    """Normalised value of the darkest voxel; used to pad images."""
    return float((stats["lo"] - stats["mean"]) / stats["std"])


def compute_new_shape(shape, spacing, target_spacing):
    shape = np.asarray(shape, dtype=np.float64)
    ratio = np.asarray(spacing, dtype=np.float64) / np.asarray(target_spacing, dtype=np.float64)
    return [int(v) for v in np.maximum(1, np.round(shape * ratio))]


def resample_array(array: np.ndarray, new_shape) -> np.ndarray:
    """Trilinear resampling (voxel centres aligned, ``align_corners=False``)."""
    new_shape = tuple(int(s) for s in new_shape)
    if tuple(array.shape) == new_shape:
        return np.array(array, dtype=np.float32, copy=True)
    tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))[None, None]
    out = F.interpolate(tensor, size=new_shape, mode="trilinear", align_corners=False)
    return out[0, 0].numpy()


def resample_label(seg: np.ndarray, new_shape, regions, region_labels) -> np.ndarray:
    """Resample a label map region by region (linear interpolation of each mask)."""
    new_shape = tuple(int(s) for s in new_shape)
    masks = np.stack([np.isin(seg, r).astype(np.float32) for r in regions])
    if tuple(seg.shape) == new_shape:
        resampled = masks
    else:
        tensor = torch.from_numpy(masks)[None]
        resampled = F.interpolate(tensor, size=new_shape, mode="trilinear", align_corners=False)[0].numpy()
    out = np.zeros(new_shape, dtype=np.uint8)
    for mask, label in zip(resampled, region_labels):
        out[mask >= 0.5] = label
    return out


def preprocess_image(image_zyx: np.ndarray, spacing_zyx, cfg: dict):
    """Normalise and resample one (already cropped) image.

    Returns the network input (float32, z/y/x at the target spacing) and a dict
    with what is needed to map predictions back.
    """
    stats = intensity_stats(image_zyx, cfg["clip_percentiles"])
    normalised = normalize(image_zyx, stats)
    new_shape = compute_new_shape(image_zyx.shape, spacing_zyx, cfg["target_spacing"])
    resampled = resample_array(normalised, new_shape)
    info = {
        "norm": stats,
        "bg": background_value(stats),
        "input_shape": [int(s) for s in image_zyx.shape],
        "input_spacing": [float(s) for s in spacing_zyx],
        "shape": [int(s) for s in new_shape],
    }
    return resampled, info
