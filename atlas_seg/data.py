"""Preprocessed dataset on disk, cross-validation splits and the random patch sampler."""
from __future__ import annotations

import os

import numpy as np
import torch
from scipy import ndimage

from .augment import crop_patch, intensity_augment, random_mirror, spatial_transform
from .utils import case_sort_key, load_json

PREPROCESSED_INDEX = "dataset_pre.json"
SPLITS_FILE = "splits.json"


# --------------------------------------------------------------------- splits
def make_splits(case_ids, meta, n_folds: int = 5, seed: int = 12345, temporal_from_year: int = 2019):
    """5 random folds + a temporal split + 'all'.

    The temporal split validates on the most recent acquisitions, which is the
    closest proxy for the ATLAS test set (the 30 most recent patients).
    """
    ids = sorted(case_ids, key=case_sort_key)
    rng = np.random.default_rng(seed)
    perm = [ids[i] for i in rng.permutation(len(ids))]
    folds = np.array_split(np.arange(len(perm)), n_folds)
    splits = {}
    for k, idx in enumerate(folds):
        val = sorted((perm[i] for i in idx), key=case_sort_key)
        splits[str(k)] = {"train": [c for c in ids if c not in val], "val": val}

    def year(c):
        try:
            return int(str(meta.get(c, {}).get("date", "0"))[:4])
        except ValueError:
            return 0

    val = [c for c in ids if year(c) >= temporal_from_year]
    if val and len(val) < len(ids):
        splits["temporal"] = {"train": [c for c in ids if c not in val], "val": val}
    splits["all"] = {"train": ids, "val": []}
    return splits


def load_preprocessed_index(pre_dir: str) -> dict:
    path = os.path.join(pre_dir, PREPROCESSED_INDEX)
    if not os.path.isfile(path):
        raise FileNotFoundError("%s not found - run preprocess.py first" % path)
    return load_json(path)


def get_split(pre_dir: str, fold: str):
    splits = load_json(os.path.join(pre_dir, SPLITS_FILE))
    if str(fold) not in splits:
        raise KeyError("fold '%s' not in %s (available: %s)" % (fold, SPLITS_FILE, ", ".join(splits)))
    entry = splits[str(fold)]
    return list(entry["train"]), list(entry["val"])


# ------------------------------------------------------- class location sampling
def sample_class_locations(seg: np.ndarray, rng, max_per_class: int = 20000, min_per_component: int = 64):
    """Voxel coordinates used to centre foreground patches.

    Tumour voxels are sampled per connected component, so that small lesions
    are not drowned by a single huge tumour.
    """
    out = {}
    liver = np.argwhere(seg > 0)
    if len(liver) > max_per_class:
        liver = liver[rng.choice(len(liver), max_per_class, replace=False)]
    out["liver"] = liver.astype(np.int32)

    tumour_mask = seg == 2
    coords = np.argwhere(tumour_mask)
    if len(coords) == 0:
        out["tumour"] = np.zeros((0, 3), dtype=np.int32)
        return out
    labels, n = ndimage.label(tumour_mask, structure=np.ones((3, 3, 3), dtype=bool))
    comp = labels[tuple(coords.T)]
    quota = max(min_per_component, max_per_class // max(1, n))
    chosen = []
    for k in range(1, n + 1):
        members = coords[comp == k]
        if len(members) > quota:
            members = members[rng.choice(len(members), quota, replace=False)]
        chosen.append(members)
    out["tumour"] = np.concatenate(chosen).astype(np.int32)
    return out


def labels_to_regions(seg: np.ndarray, regions) -> np.ndarray:
    out = np.zeros((len(regions),) + seg.shape, dtype=np.float32)
    for i, region in enumerate(regions):
        out[i] = np.isin(seg, region)
    return out


# ----------------------------------------------------------- dataset on disk
class PreprocessedCases:
    """Lazily memory-maps the preprocessed arrays (one handle set per worker process)."""

    def __init__(self, pre_dir: str, case_ids):
        self.pre_dir = pre_dir
        self.case_ids = list(case_ids)
        self.props = {c: load_json(os.path.join(pre_dir, c + ".json")) for c in self.case_ids}
        self._arrays = {}
        self._locations = {}

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = {}
        state["_locations"] = {}
        return state

    def arrays(self, cid):
        if cid not in self._arrays:
            img = np.load(os.path.join(self.pre_dir, cid + ".npy"), mmap_mode="r")
            seg = np.load(os.path.join(self.pre_dir, cid + "_seg.npy"), mmap_mode="r")
            self._arrays[cid] = (img, seg)
        return self._arrays[cid]

    def locations(self, cid):
        if cid not in self._locations:
            with np.load(os.path.join(self.pre_dir, cid + "_locs.npz")) as data:
                self._locations[cid] = {k: np.array(data[k]) for k in data.files}
        return self._locations[cid]


class PatchDataset(torch.utils.data.Dataset):
    """Draws random patches; ``len`` only fixes how many samples make one epoch.

    With ``fixed=True`` sample ``i`` is always the same patch (used for the
    per-epoch validation so that epochs are comparable).
    """

    def __init__(self, cases: PreprocessedCases, cfg: dict, num_samples: int, train: bool = True,
                 seed: int = 0, fixed: bool = False):
        self.cases = cases
        self.patch = [int(p) for p in cfg["patch_size"]]
        self.spacing = [float(s) for s in cfg["target_spacing"]]
        self.regions = cfg["regions"]
        self.p_foreground = float(cfg["oversample_foreground"])
        self.p_tumour = float(cfg["tumour_probability"])
        self.aug = cfg["augmentation"]
        self.train = train
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.fixed = fixed
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.num_samples

    def _choose_center(self, rng, cid, shape):
        if rng.random() < self.p_foreground:
            locs = self.cases.locations(cid)
            pool = locs["liver"]
            if len(locs["tumour"]) > 0 and rng.random() < self.p_tumour:
                pool = locs["tumour"]
            if len(pool) > 0:
                voxel = pool[int(rng.integers(len(pool)))].astype(np.float64)
                jitter = rng.uniform(-0.25, 0.25, size=3) * np.asarray(self.patch, dtype=np.float64)
                return voxel + jitter
        return rng.uniform(0.0, 1.0, size=3) * (np.asarray(shape, dtype=np.float64) - 1.0)

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + int(index)) if self.fixed else self.rng
        cid = self.cases.case_ids[int(rng.integers(len(self.cases.case_ids)))]
        image, seg = self.cases.arrays(cid)
        pad_value = float(self.cases.props[cid]["bg"])
        center = self._choose_center(rng, cid, image.shape)
        if self.train:
            x, y = spatial_transform(image, seg, center, self.patch, self.spacing, pad_value, rng, self.aug)
            x = intensity_augment(x, rng, self.aug, self.spacing)
            x, y = random_mirror(x, y, rng, self.aug["mirror_axes"])
        else:
            x = crop_patch(image, center, self.patch, pad_value).astype(np.float32)
            y = crop_patch(seg, center, self.patch, 0)
        target = labels_to_regions(np.ascontiguousarray(y), self.regions)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)[None]), torch.from_numpy(target)


def worker_init_fn(worker_id):
    info = torch.utils.data.get_worker_info()
    torch.set_num_threads(1)
    info.dataset.rng = np.random.default_rng(info.seed % (2 ** 32))
