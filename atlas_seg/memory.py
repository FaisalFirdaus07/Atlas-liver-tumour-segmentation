"""Out-of-memory (OOM) handling for training and inference.

Training on the 11 GB Tesla K80: an OOM error inside an iteration does not stop
the run. ``TrainingMemoryPolicy`` repeats the iteration with less memory, in
this order:

1. split the batch into micro-batches (gradient accumulation: the effective
   batch size, and therefore the optimisation, stay the same);
2. activation checkpointing (activations are recomputed in the backward pass:
   much less memory, about 30 % slower; weights and architecture unchanged);
3. if another process holds GPU memory: wait and retry;
4. skip the batch; when ``max_consecutive_skips`` batches in a row have been
   skipped, the next failure stops the run cleanly (``OutOfMemoryAbort``, exit
   code 3); the last finished epoch is in checkpoint_latest.pt.

After ``relax_after`` epochs without OOM the policy tries one level back, so a
transient OOM (e.g. another job on the same GPU) does not slow down the rest of
a long run. If the relaxed setting fails again, the next try waits twice as long.
"""
from __future__ import annotations

import gc
import time

import torch

GB = float(2 ** 30)
OOM_EXIT_CODE = 3
_OOM_MARKERS = ("out of memory", "CUBLAS_STATUS_ALLOC_FAILED", "CUDNN_STATUS_ALLOC_FAILED",
                "can't allocate memory", "not enough memory")


class OutOfMemoryAbort(Exception):
    """OOM errors persist after every fallback (deliberately not a RuntimeError)."""


def is_oom_error(exc: BaseException) -> bool:
    """True for CUDA or CPU out-of-memory errors (PyTorch < 1.13 raises them as plain RuntimeError)."""
    if isinstance(exc, OutOfMemoryAbort):
        return False
    if isinstance(exc, MemoryError):
        return True
    oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    if isinstance(oom_type, type) and isinstance(exc, oom_type):
        return True
    return isinstance(exc, RuntimeError) and any(marker in str(exc) for marker in _OOM_MARKERS)


def oom_message(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0][:200] if text else type(exc).__name__


def release_memory():
    """Free unreachable tensors and return the cached GPU blocks to the driver."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_memory(device):
    """Memory of a CUDA device in GB: ``free``, ``total``, ``reserved`` (PyTorch cache of this
    process) and ``outside`` (CUDA context + other processes); None when unavailable."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        free, total = torch.cuda.mem_get_info(device)
        reserved = torch.cuda.memory_reserved(device)
    except Exception:  # noqa: BLE001 - old PyTorch or broken context: no information
        return None
    return {"free": free / GB, "total": total / GB, "reserved": reserved / GB,
            "outside": max(0.0, (total - free - reserved) / GB)}


def describe_gpu_memory(device) -> str:
    info = gpu_memory(device)
    if info is None:
        return "GPU memory: n/a"
    return ("GPU memory: %.1f GB free of %.1f GB, %.1f GB reserved by this run, "
            "%.1f GB outside PyTorch (CUDA context + other processes)" % (
                info["free"], info["total"], info["reserved"], info["outside"]))


def retry_on_oom(fn, what, device, wait_seconds=60, max_wait_seconds=3600, log=print):
    """Call ``fn()``; after an OOM error free memory, wait and try again (start-up steps)."""
    waited = 0
    while True:
        try:
            return fn()
        except (RuntimeError, MemoryError) as exc:
            if not is_oom_error(exc) or waited >= max_wait_seconds:
                raise
            message = oom_message(exc)
        release_memory()  # after the except block: the traceback no longer pins tensors
        log("[oom] %s: %s | %s | retry in %d s" % (what, message, describe_gpu_memory(device), wait_seconds))
        time.sleep(wait_seconds)
        waited += wait_seconds


class TrainingMemoryPolicy:
    """Escalating fallbacks after OOM errors during training (see the module docstring)."""

    def __init__(self, batch_size, accumulate=1, checkpointing=False, relax_after=10, max_consecutive_skips=10,
                 wait_seconds=120, max_wait_minutes=120.0):
        self.batch_size = max(1, int(batch_size))
        self.min_accumulate = max(1, min(int(accumulate), self.batch_size))  # floors chosen by the user
        self.forced_checkpointing = bool(checkpointing)
        self.accumulate = self.min_accumulate
        self.checkpointing = self.forced_checkpointing
        self.relax_after = int(relax_after)
        self.max_consecutive_skips = int(max_consecutive_skips)
        self.wait_seconds = float(wait_seconds)
        self.max_wait_seconds = float(max_wait_minutes) * 60.0
        self.baseline_outside_gb = None
        self.epochs_since_oom = 0
        self.total_oom = 0
        self.total_skipped = 0
        self.epoch_oom = 0
        self.epoch_skipped = 0
        self._relaxed_this_epoch = False
        self._consecutive_skips = 0
        self._waited = 0.0

    # ------------------------------------------------------------------ state
    @property
    def micro_batch_size(self) -> int:
        return -(-self.batch_size // self.accumulate)

    def describe(self) -> str:
        return "micro-batch %d of batch %d, activation checkpointing %s" % (
            self.micro_batch_size, self.batch_size, "on" if self.checkpointing else "off")

    def short(self) -> str:
        """Compact tag for the epoch line ('' in the normal mode)."""
        tags = []
        if self.accumulate > 1:
            tags.append("micro-batch %d" % self.micro_batch_size)
        if self.checkpointing:
            tags.append("checkpointing")
        return ", ".join(tags)

    def apply(self, model):
        if hasattr(model, "set_checkpointing"):
            model.set_checkpointing(self.checkpointing)

    def calibrate(self, device):
        """Remember the GPU memory used outside PyTorch in a working state (CUDA context, cuDNN, other jobs)."""
        info = gpu_memory(device)
        if info is not None:
            self.baseline_outside_gb = info["outside"]

    def state_dict(self) -> dict:
        return {"accumulate": self.accumulate, "checkpointing": self.checkpointing, "relax_after": self.relax_after,
                "epochs_since_oom": self.epochs_since_oom, "total_oom": self.total_oom,
                "total_skipped": self.total_skipped}

    def load_state_dict(self, state):
        if not state:
            return
        self.accumulate = max(self.min_accumulate, min(int(state.get("accumulate", 1)), self.batch_size))
        self.checkpointing = bool(state.get("checkpointing", False)) or self.forced_checkpointing
        self.relax_after = int(state.get("relax_after", self.relax_after))
        self.epochs_since_oom = int(state.get("epochs_since_oom", 0))
        self.total_oom = int(state.get("total_oom", 0))
        self.total_skipped = int(state.get("total_skipped", 0))

    # ----------------------------------------------------------------- events
    def start_epoch(self, model, log=print):
        """Reset the per-epoch counters; after a long OOM-free period try one level back."""
        self.epoch_oom = 0
        self.epoch_skipped = 0
        self._relaxed_this_epoch = False
        if self.epochs_since_oom < self.relax_after:
            return
        if self.checkpointing and not self.forced_checkpointing:
            self.checkpointing = False
            self.apply(model)
        elif self.accumulate > self.min_accumulate:
            self.accumulate = max(self.min_accumulate, self.accumulate // 2)
        else:
            return
        self._relaxed_this_epoch = True
        self.epochs_since_oom = 0
        log("[oom] no out-of-memory error for %d epochs: trying %s" % (self.relax_after, self.describe()))

    def end_epoch(self):
        if self.epoch_oom == 0:
            self.epochs_since_oom += 1

    def on_success(self, device=None):
        self._consecutive_skips = 0
        self._waited = 0.0
        if self.baseline_outside_gb is None and device is not None:
            self.calibrate(device)

    def _gpu_busy_elsewhere(self, info) -> bool:
        if self.baseline_outside_gb is not None:  # grown by more than 1 GB since the run was working
            return info["outside"] - self.baseline_outside_gb > 1.0
        return info["outside"] > 2.5  # before the first success: far more than a CUDA context needs

    def handle_oom(self, model, device, message="", log=print) -> str:
        """Choose the next fallback after an OOM error (memory already released).

        Returns "retry" (repeat the same batch) or "skip" (drop it); raises
        ``OutOfMemoryAbort`` when nothing helps any more.
        """
        self.total_oom += 1
        self.epoch_oom += 1
        self.epochs_since_oom = 0
        if self._relaxed_this_epoch:  # the last relaxation was premature: wait longer before the next one
            self.relax_after = min(2 * self.relax_after, 160)
            self._relaxed_this_epoch = False
        if message:
            log("[oom] %s" % message)
        if self.micro_batch_size > 1:
            self.accumulate = min(self.batch_size, 2 * self.accumulate)
            log("[oom] -> %s" % self.describe())
            return "retry"
        if not self.checkpointing:
            self.checkpointing = True
            self.apply(model)
            log("[oom] -> %s" % self.describe())
            return "retry"
        info = gpu_memory(device)
        if info is not None and self._waited < self.max_wait_seconds and self._gpu_busy_elsewhere(info):
            log("[oom] %s -> the GPU seems to be used by another process; waiting %d s" % (
                describe_gpu_memory(device), self.wait_seconds))
            time.sleep(self.wait_seconds)
            self._waited += self.wait_seconds
            return "retry"
        if self._consecutive_skips >= self.max_consecutive_skips:
            raise OutOfMemoryAbort(
                "out of GPU memory on %d batches in a row, even with micro-batch 1 and activation "
                "checkpointing (%s)" % (self._consecutive_skips + 1, describe_gpu_memory(device)))
        self._consecutive_skips += 1
        self.total_skipped += 1
        self.epoch_skipped += 1
        log("[oom] batch skipped (%d in a row)" % self._consecutive_skips)
        return "skip"
