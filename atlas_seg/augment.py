"""On-the-fly augmentation of 3D patches (runs on CPU inside DataLoader workers).

Spatial transforms are built in millimetres, so rotations stay correct on the
anisotropic grid (3 mm slices, ~1 mm in-plane). Intensity transforms follow the
nnU-Net defaults and help against the scanner/sequence shift between the
training set and the (newer, mostly 3T Skyra) test set.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter


def crop_patch(volume, center, patch_size, pad_value):
    """Axis-aligned crop of ``patch_size`` around ``center``; outside voxels get ``pad_value``."""
    patch = np.asarray(patch_size, dtype=np.int64)
    start = np.floor(np.asarray(center, dtype=np.float64) - patch / 2.0 + 0.5).astype(np.int64)
    end = start + patch
    shape = np.asarray(volume.shape, dtype=np.int64)
    src_lo = np.clip(start, 0, shape)
    src_hi = np.clip(end, 0, shape)
    out = np.full(tuple(int(p) for p in patch), pad_value, dtype=volume.dtype)
    if np.all(src_hi > src_lo):
        dst_lo = src_lo - start
        dst_hi = dst_lo + (src_hi - src_lo)
        out[dst_lo[0]:dst_hi[0], dst_lo[1]:dst_hi[1], dst_lo[2]:dst_hi[2]] = \
            volume[src_lo[0]:src_hi[0], src_lo[1]:src_hi[1], src_lo[2]:src_hi[2]]
    return out


def rotation_matrix(angle_z, angle_y, angle_x):
    """Rotation acting on (z, y, x) coordinates; ``angle_z`` rotates the axial (y-x) plane."""
    cz, sz = math.cos(angle_z), math.sin(angle_z)
    cy, sy = math.cos(angle_y), math.sin(angle_y)
    cx, sx = math.cos(angle_x), math.sin(angle_x)
    rot_z = np.array([[1, 0, 0], [0, cz, -sz], [0, sz, cz]], dtype=np.float64)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rot_x = np.array([[cx, -sx, 0], [sx, cx, 0], [0, 0, 1]], dtype=np.float64)
    return rot_z @ rot_y @ rot_x


def spatial_transform(image, seg, center, patch_size, spacing, pad_value, rng, aug):
    """Random rotation/scaling around ``center``; returns (image_patch, seg_patch)."""
    do_rotation = rng.random() < aug["p_rotation"]
    do_scaling = rng.random() < aug["p_scaling"]
    if not (do_rotation or do_scaling):
        img = crop_patch(image, center, patch_size, pad_value).astype(np.float32, copy=False)
        return img, crop_patch(seg, center, patch_size, 0)

    matrix = np.eye(3)
    if do_rotation:
        a_in = math.radians(aug["rotation_inplane_deg"])
        a_out = math.radians(aug["rotation_outplane_deg"])
        matrix = rotation_matrix(rng.uniform(-a_in, a_in), rng.uniform(-a_out, a_out), rng.uniform(-a_out, a_out))
    if do_scaling:
        matrix = matrix * rng.uniform(*aug["scaling"])

    spacing = np.asarray(spacing, dtype=np.float64)
    patch = [int(p) for p in patch_size]
    # same voxel grid as crop_patch, so an identity transform gives the same patch
    patch_arr = np.asarray(patch, dtype=np.float64)
    center = np.floor(np.asarray(center, dtype=np.float64) - patch_arr / 2.0 + 0.5) + (patch_arr - 1) / 2.0
    # millimetre offset of every output voxel from the patch centre, per axis
    offsets = [((np.arange(p, dtype=np.float64) - (p - 1) / 2.0) * s) for p, s in zip(patch, spacing)]
    scaled = matrix / spacing[:, None]  # output mm -> input voxels
    coords = []
    for i in range(3):
        c = (center[i]
             + scaled[i, 0] * offsets[0][:, None, None]
             + scaled[i, 1] * offsets[1][None, :, None]
             + scaled[i, 2] * offsets[2][None, None, :])
        coords.append(c.astype(np.float32))

    shape = image.shape
    lo = [max(0, int(math.floor(float(c.min()))) - 1) for c in coords]
    hi = [min(int(s), int(math.ceil(float(c.max()))) + 2) for s, c in zip(shape, coords)]
    if any(h - l < 2 for l, h in zip(lo, hi)):
        return np.full(tuple(patch), pad_value, dtype=np.float32), np.zeros(tuple(patch), dtype=np.uint8)

    region = tuple(slice(l, h) for l, h in zip(lo, hi))
    sub_img = np.asarray(image[region], dtype=np.float32) - np.float32(pad_value)
    sub_seg = np.asarray(seg[region], dtype=np.float32)
    grid = np.stack([
        2.0 * (coords[2] - lo[2]) / (hi[2] - lo[2] - 1) - 1.0,
        2.0 * (coords[1] - lo[1]) / (hi[1] - lo[1] - 1) - 1.0,
        2.0 * (coords[0] - lo[0]) / (hi[0] - lo[0] - 1) - 1.0,
    ], axis=-1).astype(np.float32)
    grid_t = torch.from_numpy(grid)[None]
    out_img = F.grid_sample(torch.from_numpy(sub_img)[None, None], grid_t, mode="bilinear",
                            padding_mode="zeros", align_corners=True)[0, 0].numpy()
    out_seg = F.grid_sample(torch.from_numpy(sub_seg)[None, None], grid_t, mode="nearest",
                            padding_mode="zeros", align_corners=True)[0, 0].numpy()
    return out_img + np.float32(pad_value), np.rint(out_seg).astype(np.uint8)


def _gamma(x, rng, gamma_range, eps=1e-7):
    lo, hi = gamma_range
    if rng.random() < 0.5 and lo < 1:
        gamma = rng.uniform(lo, 1.0)
    else:
        gamma = rng.uniform(max(lo, 1.0), hi)
    mean, std = float(x.mean()), float(x.std())
    minimum = float(x.min())
    value_range = float(x.max()) - minimum + eps
    x = np.power((x - minimum) / value_range, gamma) * value_range + minimum
    x = (x - x.mean()) / (x.std() + 1e-8) * std + mean
    return x.astype(np.float32)


def simulate_low_resolution(x, zoom):
    shape = x.shape
    low = [max(1, int(round(s * zoom))) for s in shape]
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None]
    down = F.interpolate(t, size=low, mode="nearest")
    up = F.interpolate(down, size=shape, mode="trilinear", align_corners=False)
    return up[0, 0].numpy()


def intensity_augment(x, rng, aug, spacing):
    x = x.astype(np.float32, copy=False)
    if rng.random() < aug["p_noise"]:
        variance = rng.uniform(*aug["noise_variance"])
        x = x + rng.normal(0.0, math.sqrt(variance), size=x.shape).astype(np.float32)
    if rng.random() < aug["p_blur"]:
        sigma = rng.uniform(*aug["blur_sigma"])
        sp = np.asarray(spacing, dtype=np.float64)
        x = gaussian_filter(x, sigma=sigma * sp.min() / sp, mode="nearest").astype(np.float32)
    if rng.random() < aug["p_brightness"]:
        x = x * np.float32(rng.uniform(*aug["brightness"]))
    if rng.random() < aug["p_contrast"]:
        factor = np.float32(rng.uniform(*aug["contrast"]))
        mean, minimum, maximum = x.mean(), x.min(), x.max()
        x = np.clip((x - mean) * factor + mean, minimum, maximum)
    if rng.random() < aug["p_lowres"]:
        x = simulate_low_resolution(x, rng.uniform(*aug["lowres_zoom"]))
    if rng.random() < aug["p_gamma_inverted"]:
        x = -_gamma(-x, rng, aug["gamma"])
    if rng.random() < aug["p_gamma"]:
        x = _gamma(x, rng, aug["gamma"])
    return x.astype(np.float32, copy=False)


def random_mirror(image, seg, rng, axes):
    for axis in axes:
        if rng.random() < 0.5:
            image = np.flip(image, axis)
            seg = np.flip(seg, axis)
    return image, seg
