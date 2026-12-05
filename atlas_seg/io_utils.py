"""NIfTI input/output.

Images are brought to one fixed orientation (LPS, the orientation of every
ATLAS training image) and transposed to (z, y, x). Predictions are mapped back
exactly (flips/transposes only, no interpolation) and written with the header
and affine of the input image, so the challenge evaluator reads the same
spacing and the same voxel grid as the reference label.
"""
from __future__ import annotations

import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform

TARGET_AXCODES = ("L", "P", "S")


class ImageMeta:
    """What is needed to write a prediction back into the input image space."""

    def __init__(self, nifti, transform, shape_xyz):
        self.nifti = nifti
        self.transform = transform
        self.shape_xyz = tuple(int(s) for s in shape_xyz)


def _squeeze_to_3d(data: np.ndarray) -> np.ndarray:
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError("Expected a 3D image, got shape %s" % (data.shape,))
    return data


def load_nifti_zyx(path: str, is_label: bool = False):
    """Load a NIfTI file.

    Returns ``(array_zyx, spacing_zyx, meta)`` where ``array_zyx`` is float32
    (or uint8 for labels) in LPS orientation with the slice axis first.
    """
    nifti = nib.load(path)
    data = _squeeze_to_3d(np.asanyarray(nifti.dataobj))
    transform = ornt_transform(io_orientation(nifti.affine), axcodes2ornt(TARGET_AXCODES))
    data_t = apply_orientation(data, transform)

    zooms = np.asarray(nifti.header.get_zooms()[:3], dtype=np.float64)
    zooms_t = np.empty(3, dtype=np.float64)
    for in_axis in range(3):
        zooms_t[int(transform[in_axis, 0])] = zooms[in_axis]

    array_zyx = np.transpose(data_t, (2, 1, 0))
    if is_label:
        array_zyx = np.ascontiguousarray(np.rint(array_zyx).astype(np.uint8))
    else:
        array_zyx = np.ascontiguousarray(array_zyx, dtype=np.float32)
    spacing_zyx = zooms_t[::-1].copy()
    return array_zyx, spacing_zyx, ImageMeta(nifti, transform, data.shape)


def zyx_to_original(array_zyx: np.ndarray, meta: ImageMeta) -> np.ndarray:
    """Inverse of the reorientation done in :func:`load_nifti_zyx`."""
    data_t = np.transpose(array_zyx, (2, 1, 0))
    inverse = ornt_transform(axcodes2ornt(TARGET_AXCODES), io_orientation(meta.nifti.affine))
    data = apply_orientation(data_t, inverse)
    if tuple(data.shape) != meta.shape_xyz:
        raise RuntimeError("Shape mismatch after reorientation: %s vs %s" % (data.shape, meta.shape_xyz))
    return np.ascontiguousarray(data)


def save_segmentation(seg_zyx: np.ndarray, meta: ImageMeta, path: str) -> None:
    """Write a uint8 label map on the voxel grid of the input image."""
    seg_xyz = zyx_to_original(seg_zyx.astype(np.uint8), meta)
    reference = meta.nifti
    out = nib.Nifti1Image(seg_xyz, reference.affine, header=reference.header)
    out.set_data_dtype(np.uint8)
    out.header.set_slope_inter(1.0, 0.0)
    nib.save(out, path)
