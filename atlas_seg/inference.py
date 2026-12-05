"""Sliding-window inference, test-time augmentation, ensembling and NIfTI export.

Used by the Docker entry point (CPU) and by the validation code on the GPU server.

Out-of-memory handling: on a GPU, a case that runs out of memory is repeated with
the accumulators in CPU RAM, then with the model on the CPU. On the CPU, large
intermediate arrays are released early and the probabilities are resized one
channel at a time; ``predict_file_with_retry`` repeats an image once in
low-memory mode (float16 probability maps) after an out-of-memory error.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from .config import architecture_signature, config_from_json
from .io_utils import load_nifti_zyx, save_segmentation
from .memory import is_oom_error, oom_message, release_memory
from .network import build_network
from .postprocess import postprocess
from .preprocessing import crop_to_bbox, nonzero_bbox, preprocess_image
from .utils import strip_module_prefix, torch_load

BUNDLE_FORMAT = "atlas_seg_bundle_v1"
CHECKPOINT_FORMAT = "atlas_seg_ckpt_v1"


# --------------------------------------------------------------------------- loading
def read_model_file(path: str):
    """Return ``(config, [state_dict, ...])`` from a bundle or a training checkpoint."""
    try:
        obj = torch_load(path, map_location="cpu", weights_only=True)
    except Exception:  # older PyTorch or a file holding non-tensor objects
        obj = torch_load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or "config_json" not in obj:
        raise ValueError("%s is not an atlas_seg checkpoint or bundle" % path)
    cfg = config_from_json(obj["config_json"])
    if obj.get("format") == BUNDLE_FORMAT:
        states = obj["models"]
    else:
        states = [obj["model"]]
    return cfg, [strip_module_prefix(s) for s in states]


def load_models(paths, device="cpu"):
    """Load one or several model files (all must share the same architecture)."""
    if isinstance(paths, str):
        paths = [paths]
    cfg = None
    models = []
    for path in paths:
        this_cfg, states = read_model_file(path)
        if cfg is None:
            cfg = this_cfg
        elif architecture_signature(cfg) != architecture_signature(this_cfg):
            raise ValueError("%s has a different architecture/preprocessing than %s" % (path, paths[0]))
        for state in states:
            net = build_network(cfg)
            net.load_state_dict(state)
            net.eval()
            models.append(net.to(device))
    return models, cfg


# ---------------------------------------------------------------- sliding window
def gaussian_importance_map(patch_size, sigma_scale: float = 1.0 / 8) -> np.ndarray:
    tmp = np.zeros(patch_size, dtype=np.float32)
    tmp[tuple(p // 2 for p in patch_size)] = 1.0
    gmap = gaussian_filter(tmp, [p * sigma_scale for p in patch_size], mode="constant", cval=0.0)
    gmap /= gmap.max()
    gmap[gmap == 0] = gmap[gmap > 0].min()
    return gmap.astype(np.float32)


def window_starts(size: int, patch: int, step: float):
    if size <= patch:
        return [0]
    n = int(math.ceil((size - patch) / (patch * step))) + 1
    return [int(round(i * (size - patch) / (n - 1))) for i in range(n)]


def _forward_tta(model, x, tta_axes):
    """Average the logits over all mirror combinations of ``tta_axes`` (spatial axes 0..2)."""
    out = model(x)
    count = 1
    for k in range(1, len(tta_axes) + 1):
        for combo in itertools.combinations(tta_axes, k):
            dims = [int(a) + 2 for a in combo]
            out = out + torch.flip(model(torch.flip(x, dims)), dims)
            count += 1
    return out / count


@torch.no_grad()
def sliding_window_logits(model, image, patch_size, n_outputs, step=0.5, tta_axes=(), device="cpu",
                          pad_value=0.0, importance=None, use_amp=False, accum_device=None):
    """Run ``model`` over a whole volume (z, y, x) and return averaged logits (C, z, y, x).

    The volume and the accumulators live on ``accum_device`` (default: ``device``);
    only one patch at a time goes to ``device``. Accumulating in CPU RAM saves GPU memory.
    """
    accum_device = device if accum_device is None else accum_device
    patch_size = [int(p) for p in patch_size]
    shape = list(image.shape)
    pad = [max(0, p - s) for s, p in zip(shape, patch_size)]
    before = [p // 2 for p in pad]
    if any(pad):
        image = np.pad(image, [(b, p - b) for b, p in zip(before, pad)], mode="constant", constant_values=pad_value)
    padded_shape = image.shape
    x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None, None].to(accum_device)
    logits = torch.zeros((n_outputs,) + tuple(padded_shape), dtype=torch.float32, device=accum_device)
    weights = torch.zeros(tuple(padded_shape), dtype=torch.float32, device=accum_device)
    if importance is None:
        importance = gaussian_importance_map(patch_size)
    gmap = torch.from_numpy(importance).to(accum_device)

    starts = [window_starts(padded_shape[i], patch_size[i], step) for i in range(3)]
    for z in starts[0]:
        for y in starts[1]:
            for xx in starts[2]:
                sl = (slice(z, z + patch_size[0]), slice(y, y + patch_size[1]), slice(xx, xx + patch_size[2]))
                patch = x[(slice(None), slice(None)) + sl].to(device)
                if use_amp:
                    with torch.cuda.amp.autocast():
                        pred = _forward_tta(model, patch, tta_axes)
                else:
                    pred = _forward_tta(model, patch, tta_axes)
                logits[(slice(None),) + sl] += pred[0].float().to(accum_device) * gmap
                weights[sl] += gmap
    logits /= weights
    crop = tuple(slice(b, b + s) for b, s in zip(before, shape))
    return logits[(slice(None),) + crop]


# --------------------------------------------------------------------- predictor
class Predictor:
    """Whole-volume prediction: sliding window, mirroring TTA, ensembling, postprocessing.

    ``low_memory=True`` stores the full-resolution probabilities as float16.
    """

    def __init__(self, models, cfg, device="cpu", tta_axes=None, step=None, verbose=False, low_memory=False):
        self.models = models
        self.cfg = cfg
        self.device = torch.device(device)
        inf = cfg["inference"]
        self.tta_axes = list(inf["tta_axes"] if tta_axes is None else tta_axes)
        self.step = float(inf["step"] if step is None else step)
        self.verbose = verbose
        self.low_memory = bool(low_memory)
        self.importance = gaussian_importance_map(cfg["patch_size"])
        self.use_amp = (
            self.device.type == "cuda" and torch.cuda.is_available()
            and torch.cuda.get_device_capability(self.device)[0] >= 7
        )
        # GPU out-of-memory fallback: level 0 all on the GPU, 1 accumulators in CPU RAM, 2 model on the CPU
        self.gpu_fallback = self.device.type == "cuda"
        self.last_fallback_level = 0
        self._cpu_models = {}

    def _log(self, msg):
        if self.verbose:
            print(msg, flush=True)

    def _cpu_model(self, model):
        key = id(model)
        if key not in self._cpu_models:
            net = build_network(self.cfg)
            net.load_state_dict({k: v.detach().cpu() for k, v in strip_module_prefix(model.state_dict()).items()})
            self._cpu_models[key] = net.eval()
        return self._cpu_models[key]

    def _logits(self, model, net_input, pad_value):
        level = 0
        while True:
            try:
                if level < 2:
                    logits = sliding_window_logits(
                        model, net_input, self.cfg["patch_size"], len(self.cfg["regions"]), step=self.step,
                        tta_axes=self.tta_axes, device=self.device, pad_value=pad_value, importance=self.importance,
                        use_amp=self.use_amp, accum_device=self.device if level == 0 else "cpu")
                else:
                    logits = sliding_window_logits(
                        self._cpu_model(model), net_input, self.cfg["patch_size"], len(self.cfg["regions"]),
                        step=self.step, tta_axes=self.tta_axes, device="cpu", pad_value=pad_value,
                        importance=self.importance)
                self.last_fallback_level = level
                return logits
            except (RuntimeError, MemoryError) as exc:
                if not (self.gpu_fallback and level < 2 and is_oom_error(exc)):
                    raise
                message = oom_message(exc)
            release_memory()  # after the except block: the traceback no longer pins GPU tensors
            level += 1
            print("  [oom] %s -> %s" % (message, "accumulating in CPU RAM" if level == 1 else
                                        "running the model on the CPU"), flush=True)

    def _resize(self, channel, shape):
        """Trilinear resize of one probability map (z, y, x) to ``shape``; returns numpy float32."""
        while True:
            try:
                out = F.interpolate(channel[None, None], size=tuple(shape), mode="trilinear", align_corners=False)
                return out[0, 0].cpu().numpy()
            except (RuntimeError, MemoryError) as exc:
                if channel.device.type == "cpu" or not is_oom_error(exc):
                    raise
                message = oom_message(exc)
            release_memory()
            print("  [oom] %s -> resizing on the CPU" % message, flush=True)
            channel = channel.cpu()

    @torch.no_grad()
    def predict_probabilities(self, image_zyx, spacing_zyx):
        """Probabilities at the input resolution [2, z, y, x] (numpy float32, float16 in low-memory mode)."""
        inf = self.cfg["inference"]
        full_shape = image_zyx.shape
        bbox = nonzero_bbox(image_zyx) if inf.get("crop_to_nonzero", True) else [[0, s] for s in full_shape]
        cropped = crop_to_bbox(image_zyx, bbox)
        crop_shape = tuple(cropped.shape)
        net_input, info = preprocess_image(cropped, spacing_zyx, self.cfg)
        self._log("  network input %s (cropped %s from %s)" % (list(net_input.shape), list(crop_shape), list(full_shape)))

        probs = None
        for i, model in enumerate(self.models):
            t0 = time.time()
            p = self._logits(model, net_input, info["bg"]).sigmoid_()  # in place: the logits are not needed
            if probs is None:
                probs = p
            else:
                if p.device != probs.device:
                    probs, p = probs.cpu(), p.cpu()
                probs += p
            del p
            self._log("  model %d/%d done in %.1fs" % (i + 1, len(self.models), time.time() - t0))
        del net_input
        if len(self.models) > 1:
            probs /= len(self.models)

        # back to the input grid one channel at a time (half the peak memory of resizing both)
        out = np.zeros((probs.shape[0],) + tuple(full_shape), dtype=np.float16 if self.low_memory else np.float32)
        box = tuple(slice(lo, hi) for lo, hi in bbox)
        for c in range(probs.shape[0]):
            out[c][box] = self._resize(probs[c], crop_shape)
        return out

    def predict_file(self, input_path: str, output_path: str, probabilities_path: str = None):
        t0 = time.time()
        image, spacing, meta = load_nifti_zyx(input_path)
        self._log("%s: shape %s spacing %s" % (os.path.basename(input_path), list(image.shape),
                                              [round(float(s), 3) for s in spacing]))
        probs = self.predict_probabilities(image, spacing)
        del image
        seg = postprocess(probs, spacing, self.cfg["inference"])
        out_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(out_dir, exist_ok=True)
        save_segmentation(seg, meta, output_path)
        if probabilities_path:
            np.savez_compressed(probabilities_path, probs=probs.astype(np.float16),
                                spacing=np.asarray(spacing, dtype=np.float32))
        self._log("  saved %s (%.1fs, liver %d vox, tumour %d vox)" % (
            output_path, time.time() - t0, int((seg > 0).sum()), int((seg == 2).sum())))
        return seg


def predict_file_with_retry(predictor, input_path, output_path, probabilities_path=None):
    """``predictor.predict_file`` that survives one out-of-memory error: after freeing
    memory the image is processed again in low-memory mode (float16 probability maps)."""
    try:
        return predictor.predict_file(input_path, output_path, probabilities_path)
    except (RuntimeError, MemoryError) as exc:
        if not is_oom_error(exc):
            raise
        message = oom_message(exc)
    release_memory()
    print("[oom] %s: %s -> retrying in low-memory mode" % (os.path.basename(input_path), message), flush=True)
    previous = predictor.low_memory
    predictor.low_memory = True
    try:
        return predictor.predict_file(input_path, output_path, probabilities_path)
    finally:
        predictor.low_memory = previous


def bundle_summary(path: str) -> str:
    cfg, states = read_model_file(path)
    return json.dumps({"models": len(states), "patch_size": cfg["patch_size"],
                       "target_spacing": cfg["target_spacing"], "inference": cfg["inference"]}, indent=2)
