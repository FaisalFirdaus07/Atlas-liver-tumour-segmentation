"""Default configuration plus helpers to merge, store and compare configurations.

Every spatial quantity in this package is ordered (z, y, x): slice axis first.
"""
from __future__ import annotations

import copy
import json

DEFAULT_CONFIG = {
    "name": "atlas_unet3d_regions",
    # ------------------------------------------------------------------ data
    # Median spacing of the 60 training images is (3.0, 1.04, 1.04) mm.
    "target_spacing": [3.0, 1.0, 1.0],
    # Per-image z-score on non-zero voxels after clipping to these percentiles.
    "clip_percentiles": [0.5, 99.5],
    # Region-based training: one sigmoid output per region. The challenge scores
    # the whole liver (labels 1+2) and the tumour (label 2) separately.
    "regions": [[1, 2], [2]],
    "region_labels": [1, 2],
    "region_names": ["liver", "tumour"],
    # --------------------------------------------------------------- network
    "patch_size": [64, 160, 160],
    "base_features": 16,
    "max_features": 320,
    "max_stages": 6,
    "conv_per_stage": 2,
    "deep_supervision": True,
    # ---------------------------------------------------------- optimisation
    "batch_size": 2,
    "epochs": 300,
    "iters_per_epoch": 250,
    "val_iters": 25,
    "lr": 0.01,
    "momentum": 0.99,
    "weight_decay": 3e-5,
    "grad_clip": 12.0,
    # "auto" enables mixed precision only on GPUs with tensor cores (cc >= 7.0).
    # The Tesla K80 (cc 3.7) gains nothing from fp16, so it trains in fp32.
    "amp": "auto",
    "seed": 12345,
    # -------------------------------------------------------- patch sampling
    "oversample_foreground": 0.67,
    "tumour_probability": 0.5,
    # ---------------------------------------------------------- augmentation
    "augmentation": {
        "p_rotation": 0.2,
        "rotation_inplane_deg": 30.0,
        "rotation_outplane_deg": 10.0,
        "p_scaling": 0.2,
        "scaling": [0.8, 1.25],
        "p_noise": 0.1,
        "noise_variance": [0.0, 0.1],
        "p_blur": 0.2,
        "blur_sigma": [0.5, 1.0],
        "p_brightness": 0.15,
        "brightness": [0.75, 1.25],
        "p_contrast": 0.15,
        "contrast": [0.75, 1.25],
        "p_lowres": 0.25,
        "lowres_zoom": [0.5, 1.0],
        "p_gamma": 0.3,
        "p_gamma_inverted": 0.1,
        "gamma": [0.7, 1.5],
        "mirror_axes": [0, 1, 2],
    },
    # ------------------------------------------ inference and post-processing
    "inference": {
        "step": 0.5,
        # Mirroring test-time augmentation along y and x (4 forward passes).
        # Use [] to disable it, [0, 1, 2] for all 8 mirror combinations.
        "tta_axes": [1, 2],
        "thresholds": [0.5, 0.5],
        "crop_to_nonzero": True,
        "keep_largest_liver": True,
        "tumour_inside_liver": True,
        "min_tumour_mm3": 0.0,
        # Every ATLAS patient has at least one tumour; an empty tumour mask is
        # punished very hard by the Hausdorff/ASSD metrics, so fall back to the
        # most probable tumour component when nothing passes the threshold.
        "ensure_tumour": True,
        "fill_liver_holes": False,
    },
}

# Keys that must be identical between models that are ensembled together and
# between the preprocessing used for training and the one used at inference.
ARCHITECTURE_KEYS = (
    "target_spacing",
    "clip_percentiles",
    "regions",
    "region_labels",
    "patch_size",
    "base_features",
    "max_features",
    "max_stages",
    "conv_per_stage",
)

PREPROCESSING_KEYS = ("target_spacing", "clip_percentiles", "regions", "region_labels")


def get_default_config() -> dict:
    return copy.deepcopy(DEFAULT_CONFIG)


def deep_update(base: dict, override: dict) -> dict:
    """Recursively update ``base`` with ``override`` (in place) and return it."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def config_to_json(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True)


def config_from_json(text: str) -> dict:
    """Parse a stored configuration and fill keys that older files may lack."""
    cfg = get_default_config()
    deep_update(cfg, json.loads(text))
    return cfg


def preprocessing_signature(cfg: dict) -> str:
    return json.dumps({k: cfg[k] for k in PREPROCESSING_KEYS}, sort_keys=True)


def architecture_signature(cfg: dict) -> str:
    return json.dumps({k: cfg[k] for k in ARCHITECTURE_KEYS}, sort_keys=True)
