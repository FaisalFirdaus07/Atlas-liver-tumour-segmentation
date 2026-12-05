"""Training and validation loops with automatic out-of-memory recovery (used by train.py
and benchmark_gpu.py). The fallback strategy itself is in memory.TrainingMemoryPolicy."""
from __future__ import annotations

import numpy as np
import torch

from .loss import downsample_targets
from .memory import is_oom_error, oom_message, release_memory


def make_grad_scaler(enabled: bool):
    """GradScaler for CUDA mixed precision: the torch.amp class when it exists (recent PyTorch),
    otherwise the torch.cuda.amp one (PyTorch 1.12 on the K80 server)."""
    amp = getattr(torch, "amp", None)
    if amp is not None and hasattr(amp, "GradScaler"):
        return amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast(enabled: bool):
    return torch.autocast(device_type="cuda", enabled=enabled)


def forward_backward(net, x, y, criterion, ds_scales, scaler, accumulate=1, use_amp=False, deep_supervision=True):
    """Forward and backward pass of one batch, split into ``accumulate`` micro-batches.

    The gradients of the micro-batches are summed with weights micro/batch, so the
    update matches the one of the whole batch (only the batch Dice is computed per
    micro-batch). Returns the batch loss, or None when it is not finite.
    """
    n = x.shape[0]
    micro = -(-n // max(1, int(accumulate)))
    total = 0.0
    for xs, ys in zip(torch.split(x, micro), torch.split(y, micro)):
        with _autocast(use_amp):
            out = net(xs)
        if deep_supervision:
            loss = criterion([o.float() for o in out], downsample_targets(ys, ds_scales))
        else:
            loss = criterion(out.float(), ys)
        del out
        if not torch.isfinite(loss):
            return None
        weight = xs.shape[0] / n
        scaler.scale(loss * weight).backward()
        total += float(loss.detach()) * weight
    return total


def optimizer_step(net, optimizer, scaler, grad_clip):
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()


def train_one_epoch(net, model, loader, optimizer, scaler, criterion, ds_scales, device, use_amp, grad_clip,
                    deep_supervision, policy, log=print):
    """One training epoch. ``net`` is what runs (possibly DataParallel), ``model`` the bare network.

    An out-of-memory error does not stop the epoch: ``policy`` (TrainingMemoryPolicy)
    picks a cheaper setting and the same batch is repeated, or the batch is skipped.
    """
    net.train()
    losses = []
    not_finite = 0
    for x_cpu, y_cpu in loader:
        loss, skipped = None, False
        while True:
            optimizer.zero_grad(set_to_none=True)
            x = y = None
            try:
                x = x_cpu.to(device, non_blocking=True)
                y = y_cpu.to(device, non_blocking=True)
                loss = forward_backward(net, x, y, criterion, ds_scales, scaler, policy.accumulate, use_amp,
                                        deep_supervision)
                if loss is not None:
                    optimizer_step(net, optimizer, scaler, grad_clip)
                policy.on_success(device)
                break
            except (RuntimeError, MemoryError) as exc:
                if not is_oom_error(exc):
                    raise
                message = oom_message(exc)
            # Leaving the except block released the traceback; now drop the rest and free the cache.
            x = y = None
            optimizer.zero_grad(set_to_none=True)
            release_memory()
            if policy.handle_oom(model, device, message, log) == "skip":
                skipped = True
                break
        if skipped:
            continue
        if loss is None:
            not_finite += 1
            if not_finite > 10:
                raise RuntimeError("loss is not finite for more than 10 iterations - stopping")
            continue
        losses.append(loss)
    return float(np.mean(losses)) if losses else float("nan")


def _eval_logits(net, x, use_amp):
    with _autocast(use_amp):
        out = net(x)
    if isinstance(out, (list, tuple)):
        out = out[0]
    return out.float()


@torch.no_grad()
def validate(net, loader, base_loss, device, use_amp, n_regions, log=print):
    """Loss and pseudo-Dice per region on the fixed validation patches.

    After an out-of-memory error the batch is evaluated one patch at a time;
    if that fails too, the batch is skipped.
    """
    net.eval()
    tp = torch.zeros(n_regions, dtype=torch.float64, device=device)
    fp = torch.zeros_like(tp)
    fn = torch.zeros_like(tp)
    losses = []
    skipped = 0
    for x_cpu, y_cpu in loader:
        out = None
        for chunk in (x_cpu.shape[0], 1):  # whole batch first, then one patch at a time
            try:
                x = x_cpu.to(device, non_blocking=True)
                out = torch.cat([_eval_logits(net, xs, use_amp) for xs in torch.split(x, chunk)])
                break
            except (RuntimeError, MemoryError) as exc:
                if not is_oom_error(exc):
                    raise
                message = oom_message(exc)
            x = None
            release_memory()
            log("[oom] validation: %s" % message)
        if out is None:
            skipped += 1
            continue
        y = y_cpu.to(device, non_blocking=True)
        losses.append(float(base_loss(out, y)))
        pred = (out > 0).float()  # sigmoid(logit) > 0.5
        dims = (0, 2, 3, 4)
        tp += (pred * y).sum(dims).double()
        fp += (pred * (1 - y)).sum(dims).double()
        fn += ((1 - pred) * y).sum(dims).double()
        del out, pred, x, y
    if skipped:
        log("[oom] %d validation batches skipped" % skipped)
    denom = 2 * tp + fp + fn
    dice = torch.where(denom > 0, 2 * tp / denom.clamp(min=1e-8), torch.full_like(denom, float("nan")))
    return float(np.mean(losses)) if losses else float("nan"), [float(d) for d in dice.cpu()]
