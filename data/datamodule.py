"""Splits, statistics and DataLoader construction — one object owns the data path."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data.dataset import (
    ChannelBuilder,
    LandslideDataset,
    Normalizer,
    SamplePair,
    compute_statistics,
    discover_pairs,
)
from data.transforms import build_transforms
from utils.common import get_logger, seeded_generator, worker_init_fn


class LandslideDataModule:
    """Owns discovery, splitting, normalisation statistics and the three loaders.

    Split indices and normalisation statistics are written to the run directory
    (``splits.json`` / ``stats.json``) and re-read when present, so evaluation and
    inference months later use exactly the partition the model was trained on.
    """

    def __init__(self, cfg, run_dir: Path | None = None):
        self.cfg = cfg
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.data_cfg = cfg.data
        self.seed = int(cfg.project.seed)
        self.logger = get_logger()

        self.channel_builder = ChannelBuilder(self.data_cfg.channels, self.data_cfg.band_roles)
        self.pairs: list[SamplePair] = []
        self.splits: dict[str, list[int]] = {}
        self.normalizer: Normalizer | None = None
        self.base_dataset: LandslideDataset | None = None
        self._pos_ratio: float | None = None

    # -- paths ----------------------------------------------------------
    @property
    def in_channels(self) -> int:
        return len(self.channel_builder)

    def _resolve(self, relative: str | None) -> Path | None:
        if relative is None:
            return None
        path = Path(relative)
        return path if path.is_absolute() else Path(self.data_cfg.root) / path

    def _artifact_path(self, name: str | None, default: str) -> Path:
        candidate = Path(name or default)
        if candidate.is_absolute():
            return candidate
        base = self.run_dir or Path(".")
        return base / candidate

    # -- setup ----------------------------------------------------------
    def setup(self, stage: str = "fit") -> None:
        """Discover pairs, build splits and fit (or load) normalisation statistics."""
        image_dir = self._resolve(self.data_cfg.train_img_dir)
        mask_dir = self._resolve(self.data_cfg.train_mask_dir)
        self.pairs = discover_pairs(
            image_dir,
            mask_dir,
            self.data_cfg.img_glob,
            self.data_cfg.mask_glob,
            self.data_cfg.pair_by,
        )

        self.base_dataset = LandslideDataset(
            pairs=self.pairs,
            channel_builder=self.channel_builder,
            normalizer=Normalizer("none"),
            transform=None,
            img_key=self.data_cfg.img_key,
            mask_key=self.data_cfg.mask_key,
            num_classes=int(self.data_cfg.num_classes),
            cache_in_memory=bool(self.data_cfg.cache_in_memory),
            nan_fill=float(self.data_cfg.nan_fill),
        )

        self.splits = self._build_splits()
        self.normalizer = self._fit_or_load_statistics()
        self.base_dataset.normalizer = self.normalizer

        self.logger.info(
            "Splits — train=%d  val=%d  test=%d",
            len(self.splits["train"]),
            len(self.splits["val"]),
            len(self.splits.get("test", [])),
        )

    # -- splits ---------------------------------------------------------
    def _build_splits(self) -> dict[str, list[int]]:
        split_cfg = self.data_cfg.split
        strategy = str(split_cfg.strategy)

        if strategy == "file":
            path = split_cfg.file
            if not path:
                raise ValueError("data.split.strategy='file' requires data.split.file")
            return self._splits_from_file(Path(path))

        saved = self._artifact_path(split_cfg.save_to, "splits.json")
        if saved.exists():
            self.logger.info("Reusing saved splits from %s", saved)
            return self._splits_from_file(saved)

        n = len(self.pairs)
        rng = np.random.default_rng(self.seed)
        val_n = int(round(n * float(split_cfg.val_fraction)))
        test_n = int(round(n * float(split_cfg.test_fraction or 0.0)))

        if strategy == "stratified_positive":
            order = self._stratified_order(rng, val_n, test_n)
        elif strategy == "random":
            order = rng.permutation(n)
        else:
            raise ValueError(f"Unknown data.split.strategy: {strategy!r}")

        splits = {
            "val": sorted(int(i) for i in order[:val_n]),
            "test": sorted(int(i) for i in order[val_n : val_n + test_n]),
            "train": sorted(int(i) for i in order[val_n + test_n :]),
        }
        if not splits["train"]:
            raise ValueError("Empty training split; lower val_fraction/test_fraction")

        self._save_splits(splits, saved)
        return splits

    def _stratified_order(self, rng: np.random.Generator, val_n: int, test_n: int) -> np.ndarray:
        """Interleave landslide-bearing and empty patches across the three splits.

        With ~2% positive pixels, a plain random split can hand validation a
        materially different positive rate than training, which makes the val curve
        drift for reasons that have nothing to do with the model.
        """
        assert self.base_dataset is not None
        has_positive = np.zeros(len(self.pairs), dtype=bool)
        for i in range(len(self.pairs)):
            _, mask = self.base_dataset.read_raw(i)
            has_positive[i] = mask is not None and bool((mask > 0).any())

        positive = rng.permutation(np.flatnonzero(has_positive))
        negative = rng.permutation(np.flatnonzero(~has_positive))
        self.logger.info(
            "Patch-level balance: %d with landslide, %d without", positive.size, negative.size
        )

        # Reassemble as [val | test | train] so each stratum is proportionally
        # represented in every split.
        chunks_val, chunks_test, chunks_train = [], [], []
        total = len(self.pairs)
        for group in (positive, negative):
            if group.size == 0:
                continue
            g_val = int(round(group.size * val_n / total))
            g_test = int(round(group.size * test_n / total))
            chunks_val.append(group[:g_val])
            chunks_test.append(group[g_val : g_val + g_test])
            chunks_train.append(group[g_val + g_test :])
        return np.concatenate(chunks_val + chunks_test + chunks_train)

    def _splits_from_file(self, path: Path) -> dict[str, list[int]]:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        by_id = {pair.sample_id: i for i, pair in enumerate(self.pairs)}
        splits: dict[str, list[int]] = {}
        for name in ("train", "val", "test"):
            entries = payload.get(name, []) or []
            indices = []
            for entry in entries:
                if isinstance(entry, int):
                    indices.append(entry)
                elif entry in by_id:
                    indices.append(by_id[entry])
                else:
                    raise KeyError(f"Split file references unknown sample id {entry!r}")
            splits[name] = sorted(indices)
        overlap = set(splits["train"]) & (set(splits["val"]) | set(splits.get("test", [])))
        if overlap:
            raise ValueError(
                f"Split file leaks {len(overlap)} sample(s) between train and val/test"
            )
        return splits

    def _save_splits(self, splits: dict[str, list[int]], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            name: [self.pairs[i].sample_id for i in indices] for name, indices in splits.items()
        }
        payload["_seed"] = self.seed
        payload["_strategy"] = str(self.data_cfg.split.strategy)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        self.logger.info("Wrote splits to %s", path)

    # -- statistics -----------------------------------------------------
    def _fit_or_load_statistics(self) -> Normalizer:
        mode = str(self.data_cfg.normalize)
        if mode == "none":
            return Normalizer("none")

        path = self._artifact_path(self.data_cfg.stats_file, "stats.json")
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                state = json.load(handle)
            if len(state.get("channels", [])) not in (0, self.in_channels):
                raise ValueError(
                    f"{path} was fitted for {len(state['channels'])} channels but the "
                    f"config asks for {self.in_channels}. Delete it or point stats_file elsewhere."
                )
            self.logger.info("Loaded normalisation statistics from %s", path)
            return Normalizer.from_state_dict(state)

        assert self.base_dataset is not None
        state = compute_statistics(
            self.base_dataset,
            self.splits["train"],
            mode=mode,
            sample_size=int(self.data_cfg.stats_sample_size or 0),
            percentiles=tuple(self.data_cfg.percentile_clip),
            seed=self.seed,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2)
        self.logger.info("Wrote normalisation statistics to %s", path)
        return Normalizer.from_state_dict(state)

    # -- class balance --------------------------------------------------
    def positive_ratio(self, max_samples: int = 500) -> float:
        """Foreground pixel fraction over (a sample of) the train split."""
        if self._pos_ratio is None:
            assert self.base_dataset is not None
            indices = self.splits["train"]
            if max_samples and len(indices) > max_samples:
                rng = np.random.default_rng(self.seed)
                indices = rng.choice(indices, size=max_samples, replace=False).tolist()
            self._pos_ratio = self.base_dataset.positive_pixel_ratio(indices)
            self.logger.info("Foreground pixel ratio (train): %.4f%%", 100 * self._pos_ratio)
        return self._pos_ratio

    # -- datasets / loaders ---------------------------------------------
    def _dataset_for(self, split: str) -> Subset:
        if self.base_dataset is None:
            raise RuntimeError("Call setup() before requesting a dataset")
        train = split == "train"
        dataset = LandslideDataset(
            pairs=self.pairs,
            channel_builder=self.channel_builder,
            normalizer=self.normalizer,
            transform=build_transforms(self.cfg.augment, train=train),
            img_key=self.data_cfg.img_key,
            mask_key=self.data_cfg.mask_key,
            num_classes=int(self.data_cfg.num_classes),
            cache_in_memory=bool(self.data_cfg.cache_in_memory),
            nan_fill=float(self.data_cfg.nan_fill),
        )
        return Subset(dataset, self.splits.get(split, []))

    def _loader(
        self, split: str, shuffle: bool, batch_size: int | None = None
    ) -> DataLoader | None:
        indices = self.splits.get(split, [])
        if not indices:
            return None
        loader_cfg = self.cfg.loader
        workers = int(loader_cfg.num_workers)
        return DataLoader(
            self._dataset_for(split),
            batch_size=int(batch_size or loader_cfg.batch_size),
            shuffle=shuffle,
            num_workers=workers,
            pin_memory=bool(loader_cfg.pin_memory) and torch.cuda.is_available(),
            drop_last=(
                bool(loader_cfg.drop_last)
                and split == "train"
                and len(indices) > int(loader_cfg.batch_size)
            ),
            persistent_workers=bool(loader_cfg.persistent_workers) and workers > 0,
            prefetch_factor=int(loader_cfg.prefetch_factor) if workers > 0 else None,
            worker_init_fn=worker_init_fn,
            generator=seeded_generator(self.seed),
        )

    def train_dataloader(self) -> DataLoader:
        loader = self._loader("train", shuffle=True)
        if loader is None:
            raise RuntimeError("Training split is empty")
        return loader

    def val_dataloader(self) -> DataLoader | None:
        return self._loader("val", shuffle=False)

    def test_dataloader(self) -> DataLoader | None:
        return self._loader("test", shuffle=False)

    def predict_dataset(self, source: str | None = None) -> LandslideDataset:
        """Dataset over unlabeled inputs — a directory, a glob or a single file."""
        if self.normalizer is None:
            raise RuntimeError("Call setup() (or load statistics) before predicting")

        if source is None:
            image_dir = self._resolve(self.data_cfg.test_img_dir)
            mask_dir = self._resolve(self.data_cfg.test_mask_dir)
            pairs = discover_pairs(
                image_dir,
                mask_dir,
                self.data_cfg.img_glob,
                self.data_cfg.mask_glob,
                self.data_cfg.pair_by,
            )
        else:
            path = Path(source)
            if path.is_dir():
                pairs = discover_pairs(path, None, self.data_cfg.img_glob)
            elif path.exists():
                pairs = [SamplePair(path.stem, path)]
            else:  # treat as a glob
                files = sorted(Path().glob(source))
                if not files:
                    raise FileNotFoundError(f"No input matched: {source}")
                pairs = [SamplePair(f.stem, f) for f in files]

        return LandslideDataset(
            pairs=pairs,
            channel_builder=self.channel_builder,
            normalizer=self.normalizer,
            transform=None,
            img_key=self.data_cfg.img_key,
            mask_key=self.data_cfg.mask_key,
            num_classes=int(self.data_cfg.num_classes),
            nan_fill=float(self.data_cfg.nan_fill),
        )

    def load_statistics(self, state: dict) -> None:
        """Restore statistics from a checkpoint (inference without the run dir)."""
        self.normalizer = Normalizer.from_state_dict(state)
