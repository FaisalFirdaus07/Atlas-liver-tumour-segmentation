"""Region-based loss: binary cross-entropy + soft Dice per region, with deep supervision."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RegionDiceBCELoss(nn.Module):
    def __init__(self, batch_dice: bool = True, smooth: float = 1e-5, weight_bce: float = 1.0, weight_dice: float = 1.0):
        super().__init__()
        self.batch_dice = batch_dice
        self.smooth = smooth
        self.weight_bce = weight_bce
        self.weight_dice = weight_dice

    def forward(self, logits, target):
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
        spatial = list(range(2, logits.ndim))
        axes = [0] + spatial if self.batch_dice else spatial
        tp = (probs * target).sum(axes)
        fp = (probs * (1.0 - target)).sum(axes)
        fn = ((1.0 - probs) * target).sum(axes)
        dice = (2.0 * tp + self.smooth) / torch.clamp(2.0 * tp + fp + fn + self.smooth, min=1e-8)
        return self.weight_bce * bce + self.weight_dice * (1.0 - dice.mean())


def deep_supervision_weights(n_outputs: int):
    weights = [1.0 / (2 ** i) for i in range(n_outputs)]
    if n_outputs > 1:
        weights[-1] = 0.0  # the coarsest output is too coarse to be useful
    total = sum(weights)
    return [w / total for w in weights]


class DeepSupervisionLoss(nn.Module):
    def __init__(self, loss: nn.Module, weights):
        super().__init__()
        self.loss = loss
        self.weights = list(weights)

    def forward(self, outputs, targets):
        total = 0.0
        for weight, output, target in zip(self.weights, outputs, targets):
            if weight != 0:
                total = total + weight * self.loss(output, target)
        return total


def downsample_targets(target, scales):
    """Average-pool the (soft) region targets to the resolution of every network output."""
    out = []
    for scale in scales:
        if all(s == 1 for s in scale):
            out.append(target)
        else:
            out.append(F.avg_pool3d(target, kernel_size=scale, stride=scale))
    return out
