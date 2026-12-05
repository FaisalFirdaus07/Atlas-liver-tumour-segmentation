"""Small helpers shared by training and inference."""
from __future__ import annotations

import inspect
import json
import os
import random
from collections import OrderedDict

import numpy as np
import torch


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: str) -> None:
    """Write JSON atomically so an interrupted job never leaves a broken file."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=False)
    os.replace(tmp, path)


def torch_load(path: str, map_location="cpu", weights_only: bool = False):
    """``torch.load`` that works on old (1.12, K80 server) and new (2.x, Docker) PyTorch."""
    if "weights_only" in inspect.signature(torch.load).parameters:
        return torch.load(path, map_location=map_location, weights_only=weights_only)
    return torch.load(path, map_location=map_location)


def atomic_torch_save(obj, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def strip_module_prefix(state_dict):
    """Remove the ``module.`` prefix that ``nn.DataParallel`` adds to parameter names."""
    out = OrderedDict()
    for key, value in state_dict.items():
        out[key[7:] if key.startswith("module.") else key] = value
    return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_seconds(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h >= 24:
        d, h = divmod(h, 24)
        return "%dd %02dh %02dm" % (d, h, m)
    return "%02dh %02dm %02ds" % (h, m, s)


def case_sort_key(case_id: str):
    digits = "".join(ch for ch in case_id if ch.isdigit())
    return (int(digits) if digits else 0, case_id)
