"""Configurable 3D U-Net (nnU-Net style "plain conv" U-Net).

* conv -> instance norm -> leaky ReLU, two blocks per stage
* down-sampling with strided convolutions, up-sampling with transposed convs
* anisotropic kernels/strides derived from the voxel spacing, so 3 mm slices
  are not pooled before the in-plane resolution has caught up
* optional deep supervision (one 1x1x1 head per decoder stage)
* optional activation checkpointing (saves GPU memory, see set_checkpointing)
"""
from __future__ import annotations

import inspect

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as _checkpoint

# The classic (re-entrant) implementation exists in every supported PyTorch version;
# recent versions want the choice to be explicit.
_CHECKPOINT_KWARGS = {"use_reentrant": True} if "use_reentrant" in inspect.signature(_checkpoint).parameters else {}


def _ignore_anchor(block):
    def run(x, _anchor):
        return block(x)
    return run


def plan_topology(spacing, patch_size, max_stages: int = 6, min_feature_size: int = 4):
    """Return ``(strides, kernels)`` per stage, following the nnU-Net heuristics.

    An axis gets a 3-wide kernel and can be pooled only when its current
    spacing is at most twice the finest spacing; pooling also stops once the
    feature map would become smaller than ``min_feature_size`` along that axis.
    """
    spacing = [float(s) for s in spacing]
    size = [int(p) for p in patch_size]
    strides = [[1, 1, 1]]
    kernels = []
    while True:
        finest = min(spacing)
        kernels.append([3 if s <= 2 * finest else 1 for s in spacing])
        if len(kernels) >= max_stages:
            break
        pool = [
            2 if (s <= 2 * finest and sz >= 2 * min_feature_size and sz % 2 == 0) else 1
            for s, sz in zip(spacing, size)
        ]
        if all(p == 1 for p in pool):
            break
        strides.append(pool)
        spacing = [s * p for s, p in zip(spacing, pool)]
        size = [sz // p for sz, p in zip(size, pool)]
    return strides, kernels


def stage_features(n_stages: int, base: int, maximum: int):
    return [int(min(base * 2 ** i, maximum)) for i in range(n_stages)]


class ConvNormAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride):
        super().__init__()
        padding = [(k - 1) // 2 for k in kernel]
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel, stride=stride, padding=padding, bias=False)
        self.norm = nn.InstanceNorm3d(out_channels, eps=1e-5, affine=True)
        self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class StackedConvs(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel, first_stride, n_convs):
        layers = [ConvNormAct(in_channels, out_channels, kernel, first_stride)]
        layers += [ConvNormAct(out_channels, out_channels, kernel, [1, 1, 1]) for _ in range(n_convs - 1)]
        super().__init__(*layers)


def _init_weights(module):
    if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
        nn.init.kaiming_normal_(module.weight, a=1e-2)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class UNet3D(nn.Module):
    def __init__(self, in_channels, num_outputs, features, kernels, strides, conv_per_stage=2, deep_supervision=True):
        super().__init__()
        if not (len(features) == len(kernels) == len(strides)):
            raise ValueError("features, kernels and strides must have one entry per stage")
        self.deep_supervision = deep_supervision
        self.encoder = nn.ModuleList()
        channels = in_channels
        for feat, kernel, stride in zip(features, kernels, strides):
            self.encoder.append(StackedConvs(channels, feat, kernel, stride, conv_per_stage))
            channels = feat

        self.upsamplers = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.heads = nn.ModuleList()
        for i in range(len(features) - 1, 0, -1):
            self.upsamplers.append(
                nn.ConvTranspose3d(features[i], features[i - 1], kernel_size=strides[i], stride=strides[i], bias=False)
            )
            self.decoder.append(StackedConvs(2 * features[i - 1], features[i - 1], kernels[i - 1], [1, 1, 1], conv_per_stage))
            self.heads.append(nn.Conv3d(features[i - 1], num_outputs, kernel_size=1, bias=True))
        self.checkpointing = False
        self.apply(_init_weights)

    def set_checkpointing(self, enabled: bool):
        """Activation checkpointing during training: the activations inside every encoder and
        decoder stage are recomputed in the backward pass instead of being stored (much less
        GPU memory, about 30 % slower). Weights and outputs are unchanged."""
        self.checkpointing = bool(enabled)

    def _run(self, block, x):
        if not (self.checkpointing and self.training and torch.is_grad_enabled()):
            return block(x)
        if x.requires_grad:
            return _checkpoint(block, x, **_CHECKPOINT_KWARGS)
        # The re-entrant checkpoint only back-propagates into the block's weights when an
        # input requires grad; the network input does not, so pass a dummy one.
        anchor = torch.zeros(1, device=x.device, requires_grad=True)
        return _checkpoint(_ignore_anchor(block), x, anchor, **_CHECKPOINT_KWARGS)

    def forward(self, x):
        skips = []
        for stage in self.encoder:
            x = self._run(stage, x)
            skips.append(x)
        x = skips.pop()
        return_all = self.training and self.deep_supervision
        n_dec = len(self.decoder)
        outputs = []
        for j in range(n_dec):
            x = self.upsamplers[j](x)
            x = torch.cat((x, skips.pop()), dim=1)
            x = self._run(self.decoder[j], x)
            if return_all or j == n_dec - 1:
                outputs.append(self.heads[j](x))
        outputs = outputs[::-1]  # full resolution first
        return outputs if return_all else outputs[0]


def build_network(cfg: dict) -> UNet3D:
    strides, kernels = plan_topology(cfg["target_spacing"], cfg["patch_size"], cfg["max_stages"])
    check_patch_size(cfg["patch_size"], strides)
    features = stage_features(len(strides), cfg["base_features"], cfg["max_features"])
    return UNet3D(
        in_channels=1,
        num_outputs=len(cfg["regions"]),
        features=features,
        kernels=kernels,
        strides=strides,
        conv_per_stage=cfg["conv_per_stage"],
        deep_supervision=cfg["deep_supervision"],
    )


def check_patch_size(patch_size, strides):
    total = np.prod(np.asarray(strides, dtype=np.int64), axis=0)
    for p, t in zip(patch_size, total):
        if p % t != 0:
            raise ValueError("patch size %s is not divisible by the total stride %s" % (list(patch_size), total.tolist()))


def deep_supervision_scales(cfg: dict):
    """Cumulative down-sampling factor of every network output (full resolution first)."""
    strides, _ = plan_topology(cfg["target_spacing"], cfg["patch_size"], cfg["max_stages"])
    scales = []
    current = np.ones(3, dtype=np.int64)
    for k in range(len(strides) - 1):
        if k > 0:
            current = current * np.asarray(strides[k], dtype=np.int64)
        scales.append([int(v) for v in current])
    return scales


def describe_network(cfg: dict) -> str:
    strides, kernels = plan_topology(cfg["target_spacing"], cfg["patch_size"], cfg["max_stages"])
    features = stage_features(len(strides), cfg["base_features"], cfg["max_features"])
    net = build_network(cfg)
    n_params = sum(p.numel() for p in net.parameters())
    lines = ["U-Net 3D, %d stages, %.2f M parameters" % (len(strides), n_params / 1e6)]
    for i, (f, k, s) in enumerate(zip(features, kernels, strides)):
        lines.append("  stage %d: features %3d  kernel %s  stride %s" % (i, f, k, s))
    return "\n".join(lines)
