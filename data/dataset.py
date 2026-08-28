"""Dataset for HDF5 multi-spectral landslide patches (Landslide4Sense layout).

Raw cube layout per patch file (``<root>/TrainData/img/image_*.h5``)::

    key "img"  -> float32/int16 array of shape (H, W, 14)
                  bands  0..11 : Sentinel-2 B1..B12
                  band     12  : slope
                  band     13  : DEM / elevation
    key "mask" -> uint8 array of shape (H, W), 1 = landslide, 0 = background

Design notes (differences from the original notebooks):

* Files are read **lazily** per item instead of being materialised into one giant
  ``np.zeros((3799, 128, 128, 6))`` float64 array (~2.2 GB, doubled again by the
  train/val split copy).
* Image/mask pairing is done on the **numeric id parsed from the filename**, not on
  two independent ``sorted(glob(...))`` calls.  Lexicographic sorting places
  ``image_10.h5`` before ``image_2.h5``; the pairing only survived in the notebook
  because both sides happened to be misordered identically, which is not a property
  anyone should rely on.
* Normalisation uses **fixed dataset statistics** rather than each patch's own max.
  Per-patch scaling makes a pixel's value depend on the brightest pixel next to it,
  which is neither reproducible at inference time nor comparable between patches.
* NaN **and** infinity are scrubbed.  The notebook's ``data[np.isnan(data)] = 1e-6``
  ran before NDVI was computed and never handled the ``inf`` produced when
  ``NIR + Red == 0``, so infinities reached the network.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.common import get_logger

EPS = 1e-6

# Spectral indices are (A - B) / (A + B) over two band roles unless noted.
_NORMALIZED_DIFFERENCE = {
    "ndvi": ("nir", "red"),      # vegetation — landslides strip it, so it drops sharply
    "ndwi": ("green", "nir"),    # water
    "ndmi": ("nir", "swir1"),    # moisture
}


@dataclass(frozen=True)
class SamplePair:
    """One image file plus its optional mask, keyed by a stable sample id."""

    sample_id: str
    image_path: Path
    mask_path: Path | None = None


def _numeric_id(path: Path) -> tuple[int, ...]:
    """All integers in a filename, e.g. ``image_10.h5`` -> ``(10,)``."""
    return tuple(int(n) for n in re.findall(r"\d+", path.stem))


def discover_pairs(
    image_dir: str | os.PathLike,
    mask_dir: str | os.PathLike | None = None,
    image_glob: str = "*.h5",
    mask_glob: str = "*.h5",
    pair_by: str = "numeric_id",
) -> list[SamplePair]:
    """Enumerate image files and align them with masks.

    ``pair_by="numeric_id"`` matches on the integers embedded in the filename and
    raises on any unmatched image, so a broken dataset fails loudly at startup
    instead of silently training on shuffled labels.
    """
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    images = sorted(image_dir.glob(image_glob), key=lambda p: (_numeric_id(p), p.name))
    if not images:
        raise FileNotFoundError(f"No files matching {image_glob!r} in {image_dir}")

    if mask_dir is None:
        return [SamplePair(p.stem, p) for p in images]

    mask_dir = Path(mask_dir)
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")
    masks = sorted(mask_dir.glob(mask_glob), key=lambda p: (_numeric_id(p), p.name))

    if pair_by == "sorted":
        if len(images) != len(masks):
            raise ValueError(
                f"pair_by='sorted' needs equal counts, got {len(images)} images "
                f"and {len(masks)} masks. Use pair_by='numeric_id'."
            )
        return [SamplePair(i.stem, i, m) for i, m in zip(images, masks)]

    if pair_by != "numeric_id":
        raise ValueError(f"Unknown pair_by: {pair_by!r} (expected numeric_id or sorted)")

    by_id: dict[tuple[int, ...], Path] = {}
    for mask in masks:
        key = _numeric_id(mask)
        if not key:
            raise ValueError(f"Cannot parse a numeric id from mask filename: {mask.name}")
        if key in by_id:
            raise ValueError(f"Duplicate mask id {key} ({by_id[key].name} vs {mask.name})")
        by_id[key] = mask

    pairs, missing = [], []
    for image in images:
        key = _numeric_id(image)
        mask = by_id.get(key)
        if mask is None:
            missing.append(image.name)
            continue
        pairs.append(SamplePair("_".join(map(str, key)) or image.stem, image, mask))

    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} image(s) have no matching mask (e.g. {preview}). "
            f"Checked {mask_dir} with glob {mask_glob!r}."
        )
    get_logger().info("Discovered %d image/mask pairs in %s", len(pairs), image_dir)
    return pairs


# --------------------------------------------------------------------------- #
# Channel recipe
# --------------------------------------------------------------------------- #
class ChannelBuilder:
    """Turns a raw ``(H, W, B)`` cube into the ordered feature stack from the config.

    Each recipe entry is either ``{band: <int>}`` (a raw band) or
    ``{index: <name>}`` (a derived spectral index).  ``len(builder)`` is the model's
    ``in_channels``, so the two can never drift apart.
    """

    def __init__(self, recipe: Sequence[Mapping[str, Any]], band_roles: Mapping[str, int]):
        if not recipe:
            raise ValueError("data.channels is empty; specify at least one band or index")
        self.recipe = [dict(entry) for entry in recipe]
        self.band_roles = dict(band_roles)
        self.names: list[str] = []
        for entry in self.recipe:
            if "band" in entry:
                self.names.append(f"band{int(entry['band'])}")
            elif "index" in entry:
                name = str(entry["index"]).lower()
                if name not in _NORMALIZED_DIFFERENCE and name not in {"bsi", "savi"}:
                    raise ValueError(f"Unknown spectral index: {name!r}")
                self.names.append(name)
            else:
                raise ValueError(f"Channel entry needs 'band' or 'index', got {entry!r}")

    def __len__(self) -> int:
        return len(self.recipe)

    def _role(self, cube: np.ndarray, role: str) -> np.ndarray:
        if role not in self.band_roles:
            raise ValueError(f"data.band_roles is missing {role!r}, needed by a spectral index")
        return cube[..., int(self.band_roles[role])]

    def __call__(self, cube: np.ndarray) -> np.ndarray:
        """Return ``(C, H, W)`` float32 with the recipe applied."""
        cube = np.asarray(cube, dtype=np.float32)
        if cube.ndim != 3:
            raise ValueError(f"Expected an (H, W, B) cube, got shape {cube.shape}")
        # Scrub before any arithmetic so bad values cannot propagate through ratios.
        cube = np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0)

        out = np.empty((len(self.recipe), *cube.shape[:2]), dtype=np.float32)
        for i, entry in enumerate(self.recipe):
            if "band" in entry:
                band = int(entry["band"])
                if band >= cube.shape[-1]:
                    raise IndexError(
                        f"Band {band} requested but the cube only has {cube.shape[-1]} bands"
                    )
                out[i] = cube[..., band]
            else:
                out[i] = self._index(cube, str(entry["index"]).lower())
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def _index(self, cube: np.ndarray, name: str) -> np.ndarray:
        if name in _NORMALIZED_DIFFERENCE:
            a_role, b_role = _NORMALIZED_DIFFERENCE[name]
            a, b = self._role(cube, a_role), self._role(cube, b_role)
            # Guarded denominator: bare (a - b) / (a + b) yields inf on dead pixels.
            return (a - b) / np.where(np.abs(a + b) < EPS, EPS, a + b)
        if name == "savi":  # soil-adjusted vegetation index, L = 0.5
            nir, red = self._role(cube, "nir"), self._role(cube, "red")
            denom = nir + red + 0.5
            return 1.5 * (nir - red) / np.where(np.abs(denom) < EPS, EPS, denom)
        if name == "bsi":  # bare soil index — high over fresh landslide scars
            swir1, red = self._role(cube, "swir1"), self._role(cube, "red")
            nir, blue = self._role(cube, "nir"), self._role(cube, "blue")
            num, denom = (swir1 + red) - (nir + blue), (swir1 + red) + (nir + blue)
            return num / np.where(np.abs(denom) < EPS, EPS, denom)
        raise ValueError(f"Unknown spectral index: {name!r}")


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
class Normalizer:
    """Channel-wise standardisation with statistics fitted on the train split only."""

    def __init__(
        self,
        mode: str = "dataset",
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
        percentiles: Sequence[float] | None = None,
        lo: Sequence[float] | None = None,
        hi: Sequence[float] | None = None,
    ):
        self.mode = mode
        self.mean = None if mean is None else np.asarray(mean, np.float32)[:, None, None]
        self.std = None if std is None else np.asarray(std, np.float32)[:, None, None]
        self.lo = None if lo is None else np.asarray(lo, np.float32)[:, None, None]
        self.hi = None if hi is None else np.asarray(hi, np.float32)[:, None, None]
        self.percentiles = tuple(percentiles or (2.0, 98.0))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.mode == "none":
            return x
        if self.mode == "dataset":
            if self.mean is None or self.std is None:
                raise RuntimeError("Normalizer(mode='dataset') used before statistics were fitted")
            return (x - self.mean) / np.maximum(self.std, EPS)
        if self.mode == "percentile":
            if self.lo is None or self.hi is None:
                raise RuntimeError(
                    "Normalizer(mode='percentile') used before statistics were fitted"
                )
            return np.clip((x - self.lo) / np.maximum(self.hi - self.lo, EPS), 0.0, 1.0)
        raise ValueError(f"Unknown normalize mode: {self.mode!r}")

    def state_dict(self) -> dict:
        def as_list(a):
            return None if a is None else a.reshape(-1).astype(float).tolist()

        return {
            "mode": self.mode,
            "mean": as_list(self.mean),
            "std": as_list(self.std),
            "lo": as_list(self.lo),
            "hi": as_list(self.hi),
            "percentiles": list(self.percentiles),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "Normalizer":
        return cls(
            mode=state.get("mode", "dataset"),
            mean=state.get("mean"),
            std=state.get("std"),
            lo=state.get("lo"),
            hi=state.get("hi"),
            percentiles=state.get("percentiles"),
        )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class LandslideDataset(Dataset):
    """Lazily-read HDF5 patches with a configurable channel recipe.

    Returns ``{"image": (C, H, W) float32, "mask": (H, W) long | (1, H, W) float32,
    "id": str}``.  For binary tasks the mask is float in ``{0., 1.}`` shaped
    ``(1, H, W)`` so it lines up with the logits; for multi-class it is a
    ``(H, W)`` int64 class-index map.
    """

    def __init__(
        self,
        pairs: Sequence[SamplePair],
        channel_builder: ChannelBuilder,
        normalizer: Normalizer | None = None,
        transform: Callable | None = None,
        img_key: str = "img",
        mask_key: str = "mask",
        num_classes: int = 1,
        cache_in_memory: bool = False,
        nan_fill: float = 0.0,
    ):
        self.pairs = list(pairs)
        self.channel_builder = channel_builder
        self.normalizer = normalizer or Normalizer("none")
        self.transform = transform
        self.img_key = img_key
        self.mask_key = mask_key
        self.num_classes = num_classes
        self.nan_fill = float(nan_fill)
        self.cache_in_memory = cache_in_memory
        self._cache: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
        # h5py handles are not fork-safe: cache per process, keyed by pid.
        self._handles: dict[tuple[int, str], h5py.File] = {}
        self._handle_pid = os.getpid()

    def __len__(self) -> int:
        return len(self.pairs)

    @property
    def in_channels(self) -> int:
        return len(self.channel_builder)

    def _open(self, path: Path) -> h5py.File:
        pid = os.getpid()
        if pid != self._handle_pid:  # we were forked into a worker
            self._handles.clear()
            self._handle_pid = pid
        key = (pid, str(path))
        handle = self._handles.get(key)
        if handle is None:
            handle = h5py.File(path, "r", swmr=False)
            self._handles[key] = handle
        return handle

    def _read(self, path: Path, key: str) -> np.ndarray:
        handle = self._open(path)
        if key not in handle:
            available = ", ".join(handle.keys())
            raise KeyError(f"Key {key!r} not in {path.name}; available keys: [{available}]")
        return np.asarray(handle[key][()])

    def read_raw(self, index: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Feature stack ``(C, H, W)`` before normalisation, plus the raw mask."""
        if self.cache_in_memory and index in self._cache:
            return self._cache[index]

        pair = self.pairs[index]
        image = self.channel_builder(self._read(pair.image_path, self.img_key))

        mask = None
        if pair.mask_path is not None:
            mask = self._read(pair.mask_path, self.mask_key)
            if mask.ndim == 3:  # (H, W, 1) or a one-hot cube
                mask = mask[..., 0] if mask.shape[-1] == 1 else mask.argmax(-1)
            if mask.shape != image.shape[1:]:
                raise ValueError(
                    f"Mask/image size mismatch for {pair.sample_id}: "
                    f"mask {mask.shape} vs image {image.shape[1:]}"
                )
        if self.cache_in_memory:
            self._cache[index] = (image, mask)
        return image, mask

    def __getitem__(self, index: int) -> dict[str, Any]:
        image, mask = self.read_raw(index)
        image = self.normalizer(image)
        image = np.nan_to_num(image, nan=self.nan_fill, posinf=self.nan_fill, neginf=self.nan_fill)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        sample: dict[str, Any] = {
            "image": torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)),
            "id": self.pairs[index].sample_id,
        }
        if mask is not None:
            if self.num_classes == 1:
                target = torch.from_numpy(
                    np.ascontiguousarray(mask, dtype=np.float32)
                ).unsqueeze(0)
                # Landslide4Sense masks are already {0, 1}; guard against {0, 255}.
                if target.numel() and target.max() > 1.0:
                    target = (target > 0).float()
            else:
                target = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.int64))
            sample["mask"] = target
        return sample

    def positive_pixel_ratio(self, indices: Sequence[int] | None = None) -> float:
        """Fraction of foreground pixels — the class-imbalance number that drives
        ``loss.pos_weight=auto``."""
        positives = total = 0
        for index in indices if indices is not None else range(len(self)):
            _, mask = self.read_raw(int(index))
            if mask is None:
                continue
            binary = (mask > 0) if self.num_classes == 1 else (mask > 0)
            positives += int(binary.sum())
            total += int(binary.size)
        return positives / total if total else 0.0

    def close(self) -> None:
        for handle in self._handles.values():
            try:
                handle.close()
            except Exception:  # pragma: no cover - best effort
                pass
        self._handles.clear()

    def __del__(self):  # pragma: no cover - interpreter shutdown
        self.close()

    def __getstate__(self):
        """Never pickle live HDF5 handles into a DataLoader worker."""
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def compute_statistics(
    dataset: LandslideDataset,
    indices: Sequence[int],
    mode: str = "dataset",
    sample_size: int = 1000,
    percentiles: Sequence[float] = (2.0, 98.0),
    seed: int = 42,
) -> dict:
    """Fit channel statistics on ``indices`` (the train split) with Welford's algorithm.

    Streaming rather than stacking every patch keeps peak memory at a few MB, and
    fitting on train indices only keeps validation and test genuinely held out.
    """
    if mode == "none":
        return Normalizer("none").state_dict()

    rng = np.random.default_rng(seed)
    chosen = np.asarray(indices)
    if sample_size and 0 < sample_size < len(chosen):
        chosen = rng.choice(chosen, size=sample_size, replace=False)

    logger = get_logger()
    logger.info("Fitting %s statistics on %d patches ...", mode, len(chosen))
    channels = dataset.in_channels

    if mode == "percentile":
        # Percentiles need order statistics, so subsample pixels per patch.
        reservoir = [[] for _ in range(channels)]
        for index in chosen:
            image, _ = dataset.read_raw(int(index))
            flat = image.reshape(channels, -1)
            take = rng.choice(flat.shape[1], size=min(512, flat.shape[1]), replace=False)
            for c in range(channels):
                reservoir[c].append(flat[c, take])
        lo, hi = [], []
        for c in range(channels):
            values = np.concatenate(reservoir[c])
            low, high = np.percentile(values, percentiles)
            lo.append(float(low))
            hi.append(float(high))
        state = Normalizer("percentile", lo=lo, hi=hi, percentiles=percentiles).state_dict()
    else:
        count = np.zeros(channels, np.float64)
        mean = np.zeros(channels, np.float64)
        m2 = np.zeros(channels, np.float64)
        for index in chosen:
            image, _ = dataset.read_raw(int(index))
            flat = image.reshape(channels, -1).astype(np.float64)
            n = flat.shape[1]
            batch_mean = flat.mean(axis=1)
            batch_var = flat.var(axis=1)
            delta = batch_mean - mean
            total = count + n
            mean += delta * (n / total)
            m2 += batch_var * n + delta**2 * count * n / total
            count = total
        std = np.sqrt(np.maximum(m2 / np.maximum(count, 1), 0.0))
        state = Normalizer("dataset", mean=mean.tolist(), std=std.tolist()).state_dict()

    state["fitted_on"] = int(len(chosen))
    state["channels"] = dataset.channel_builder.names
    summary = {
        k: np.round(v, 4).tolist()
        for k, v in state.items()
        if isinstance(v, list) and v and isinstance(v[0], float)
    }
    logger.info("Statistics: %s", summary)
    return state
