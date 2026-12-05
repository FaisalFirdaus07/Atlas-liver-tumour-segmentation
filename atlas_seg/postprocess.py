"""Turn region probabilities into the final label map (0 background, 1 liver, 2 tumour)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

_FULL_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, n = ndimage.label(mask, structure=_FULL_CONNECTIVITY)
    if n <= 1:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(sizes.argmax())


def remove_small_components(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    if min_voxels <= 1 or not mask.any():
        return mask
    labels, n = ndimage.label(mask, structure=_FULL_CONNECTIVITY)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_voxels
    keep[0] = False
    return keep[labels]


def postprocess(probs: np.ndarray, spacing_zyx, params: dict) -> np.ndarray:
    """``probs`` has shape (2, z, y, x): channel 0 whole liver, channel 1 tumour."""
    thr_liver, thr_tumour = params.get("thresholds", [0.5, 0.5])
    liver = probs[0] >= thr_liver
    tumour = probs[1] >= thr_tumour
    # A tumour voxel is also a liver voxel (whole liver = healthy liver + tumour).
    liver |= tumour

    if not liver.any():
        # Never return an empty liver: the challenge evaluator divides by the
        # predicted liver volume when it computes the tumour burden.
        peak = float(probs[0].max())
        liver = probs[0] >= 0.5 * peak if peak > 0 else np.zeros_like(liver)
        if not liver.any():
            liver[tuple(np.unravel_index(int(np.argmax(probs[0])), liver.shape))] = True

    if params.get("keep_largest_liver", True):
        liver = largest_component(liver)
    if params.get("fill_liver_holes", False):
        liver = ndimage.binary_fill_holes(liver)

    if params.get("tumour_inside_liver", True):
        tumour &= liver

    voxel_mm3 = float(np.prod(spacing_zyx))
    min_tumour_mm3 = float(params.get("min_tumour_mm3", 0.0))
    if min_tumour_mm3 > 0:
        tumour = remove_small_components(tumour, int(np.ceil(min_tumour_mm3 / voxel_mm3)))

    if params.get("ensure_tumour", True) and not tumour.any():
        candidate = np.where(liver, probs[1], 0.0)
        peak = float(candidate.max())
        if peak > 0:
            tumour = largest_component(candidate >= 0.5 * peak)

    seg = np.zeros(probs.shape[1:], dtype=np.uint8)
    seg[liver] = 1
    seg[tumour] = 2
    return seg
