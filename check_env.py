#!/usr/bin/env python3
"""Check that this Python environment can train on the local GPUs (run on the server).

The Tesla K80 has compute capability 3.7 (sm_37). Recent PyTorch wheels no
longer contain kernels for it, which shows up as "no kernel image is available
for execution on the device". This script detects that before a long job starts.
"""
from __future__ import annotations

import importlib
import platform
import sys


def version_of(module_name):
    try:
        module = importlib.import_module(module_name)
        return getattr(module, "__version__", "installed")
    except Exception as exc:  # noqa: BLE001
        return "MISSING (%s)" % exc.__class__.__name__


def main():
    ok = True
    print("python      %s (%s)" % (platform.python_version(), sys.executable))
    for name in ("numpy", "scipy", "nibabel", "matplotlib"):
        print("%-11s %s" % (name, version_of(name)))
    print("-- official ATLAS metrics (optional) --")
    for name in ("SimpleITK", "medpy", "pandas"):
        print("%-11s %s" % (name, version_of(name)))

    try:
        import torch
    except ImportError:
        print("torch       MISSING")
        sys.exit(1)
    print("-- PyTorch --")
    print("torch       %s | CUDA build %s | cuDNN %s" % (torch.__version__, torch.version.cuda,
                                                       torch.backends.cudnn.version()))
    if not torch.cuda.is_available():
        print("CUDA        NOT available (no GPU visible or driver problem)")
        sys.exit(1)
    arch_list = torch.cuda.get_arch_list()
    print("arch list   %s" % " ".join(arch_list))
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        sm = "sm_%d%d" % (props.major, props.minor)
        supported = sm in arch_list or any(a.startswith("compute_") and int(a[8:]) <= props.major * 10 + props.minor
                                           for a in arch_list)
        status = "OK"
        try:
            x = torch.randn(1, 1, 16, 32, 32, device="cuda:%d" % i, requires_grad=True)
            conv = torch.nn.Conv3d(1, 4, 3, padding=1).to("cuda:%d" % i)
            conv(x).mean().backward()
            torch.cuda.synchronize(i)
        except Exception as exc:  # noqa: BLE001
            status = "FAILED: %s" % str(exc).splitlines()[0]
            ok = False
        print("GPU %d       %s | %s | %.1f GB | kernels in wheel: %s | conv3d test: %s" % (
            i, props.name, sm, props.total_memory / 2 ** 30, "yes" if supported else "NO", status))
        if not supported:
            ok = False
    if not ok:
        print("\n=> This PyTorch build cannot use the GPU. For a Tesla K80 install torch 1.12.1+cu113 "
              "(see server/setup_env.sh).")
        sys.exit(1)
    print("\n=> Environment OK for training.")


if __name__ == "__main__":
    main()
