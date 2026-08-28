"""Reproducibility, device selection, logging and checkpoint helpers."""

from __future__ import annotations

import csv
import logging
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

LOGGER_NAME = "landslide"


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed every RNG the pipeline touches.

    The notebooks called ``train_test_split`` without ``random_state`` and never
    seeded torch/numpy, so no two runs were comparable.  ``deterministic`` also
    pins cuDNN algorithm selection, which costs some throughput but makes a run
    bit-reproducible on the same hardware.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # pragma: no cover - older torch
            pass
    else:
        torch.backends.cudnn.benchmark = True


def worker_init_fn(worker_id: int) -> None:
    """Give each DataLoader worker a distinct, run-reproducible numpy seed."""
    seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(seed)
    random.seed(seed)


def seeded_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #
def resolve_device(spec: str = "auto") -> torch.device:
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(spec)


def amp_dtype(device: torch.device) -> torch.dtype:
    """Prefer bf16 (no GradScaler, no overflow) when the GPU supports it."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def setup_logger(run_dir: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


class CSVLogger:
    """Append-only CSV of per-epoch metrics; the header adapts to the first row."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fields: list[str] | None = None
        if self.path.exists():
            with self.path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                self._fields = next(reader, None)

    def log(self, row: Mapping[str, Any]) -> None:
        if self._fields is None:
            self._fields = list(row.keys())
            with self.path.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(self._fields)
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow([row.get(key, "") for key in self._fields])


@dataclass
class AverageMeter:
    """Running mean that weights by batch size."""

    total: float = 0.0
    count: float = 0.0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / self.count if self.count else 0.0

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0.0


@dataclass
class Timer:
    start: float = field(default_factory=time.perf_counter)

    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    def reset(self) -> None:
        self.start = time.perf_counter()


def format_metrics(metrics: Mapping[str, float], precision: int = 4) -> str:
    return "  ".join(
        f"{k}={v:.{precision}f}" for k, v in metrics.items() if isinstance(v, (int, float))
    )


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), tmp)
    os.replace(tmp, path)  # atomic: a killed job never leaves a truncated ckpt


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict:
    # weights_only=False: our checkpoints carry the config dict, not just tensors.
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # pragma: no cover - torch < 2.0
        return torch.load(path, map_location=map_location)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Strip DataParallel / torch.compile wrappers before saving weights."""
    inner = getattr(model, "module", model)
    return getattr(inner, "_orig_mod", inner)
