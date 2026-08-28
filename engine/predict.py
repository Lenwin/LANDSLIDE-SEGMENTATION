"""Inference on unlabeled patches and on full scenes larger than the training window."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.dataset import ChannelBuilder, LandslideDataset, Normalizer
from engine.evaluator import tta_logits
from utils.common import get_logger, load_checkpoint
from utils.metrics import binary_stats_from_masks


def load_model_from_checkpoint(
    checkpoint_path: str | Path, device: torch.device, use_ema: bool = True
) -> tuple[nn.Module, Any, dict]:
    """Rebuild the exact model a checkpoint was trained with.

    Because the checkpoint stores the full config plus the normalisation statistics,
    inference does not depend on the run directory still existing or on the config
    file still saying what it said at training time.
    """
    from models.architectures import build_model
    from utils.config import Config

    state = load_checkpoint(checkpoint_path, map_location=device)
    if "config" not in state:
        raise KeyError(
            f"{checkpoint_path} has no embedded config; it was not written by this trainer."
        )
    cfg = Config(state["config"])
    builder = ChannelBuilder(cfg.data.channels, cfg.data.band_roles)
    model = build_model(cfg, in_channels=len(builder), out_channels=int(cfg.data.num_classes))

    weights = state["ema"] if (use_ema and state.get("ema")) else state["model"]
    model.load_state_dict(weights)
    model.to(device).eval()

    get_logger().info(
        "Loaded %s (epoch %s, best %s=%.4f)",
        checkpoint_path, state.get("epoch"), cfg.train.monitor, float(state.get("best_score", 0.0)),
    )
    return model, cfg, state


def _cosine_window(size: int, device: torch.device) -> torch.Tensor:
    """2-D raised-cosine weights, ~0 at the tile border and 1 at the centre.

    Blending overlapping tiles with this instead of averaging uniformly removes the
    grid seams that otherwise appear where a landslide straddles a tile boundary and
    the model only saw half of it.
    """
    ramp = torch.hann_window(size, periodic=False, device=device).clamp_min(1e-3)
    return (ramp[:, None] * ramp[None, :]).unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def sliding_window_inference(
    model: nn.Module,
    image: torch.Tensor,
    window: int = 128,
    overlap: float = 0.25,
    batch_size: int = 32,
    num_classes: int = 1,
    use_tta: bool = False,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Tile a scene, run the model, and cosine-blend the overlapping predictions.

    ``image`` is ``(C, H, W)``; the returned tensor is ``(num_classes, H, W)`` of
    logits.  Scenes smaller than the window are reflect-padded rather than rejected.
    """
    device = device or next(model.parameters()).device
    image = image.to(device)
    channels, height, width = image.shape

    pad_h = max(0, window - height)
    pad_w = max(0, window - width)
    if pad_h or pad_w:
        # Reflect padding is only defined while the pad is smaller than the axis it
        # mirrors; a scene narrower than half a window falls back to edge replication.
        mode = "reflect" if (pad_h < height and pad_w < width) else "replicate"
        image = F.pad(image.unsqueeze(0), (0, pad_w, 0, pad_h), mode=mode).squeeze(0)
    _, padded_h, padded_w = image.shape

    stride = max(int(window * (1.0 - overlap)), 1)
    ys = list(range(0, max(padded_h - window, 0) + 1, stride))
    xs = list(range(0, max(padded_w - window, 0) + 1, stride))
    # Always include the far edge so the last strip of the scene is covered.
    if ys[-1] + window < padded_h:
        ys.append(padded_h - window)
    if xs[-1] + window < padded_w:
        xs.append(padded_w - window)

    logits = torch.zeros(num_classes, padded_h, padded_w, device=device, dtype=torch.float32)
    weights = torch.zeros(1, padded_h, padded_w, device=device, dtype=torch.float32)
    blend = _cosine_window(window, device)

    coords = [(y, x) for y in ys for x in xs]
    for start in range(0, len(coords), batch_size):
        chunk = coords[start : start + batch_size]
        tiles = torch.stack([image[:, y : y + window, x : x + window] for y, x in chunk])
        out = (tta_logits(model, tiles) if use_tta else model(tiles)).float()
        out = out * blend
        for (y, x), tile_logits in zip(chunk, out):
            logits[:, y : y + window, x : x + window] += tile_logits
            weights[:, y : y + window, x : x + window] += blend[0]

    logits = logits / weights.clamp_min(1e-6)
    return logits[:, :height, :width]


def _to_probability(logits: torch.Tensor, num_classes: int) -> np.ndarray:
    if num_classes == 1:
        probs = torch.sigmoid(logits)
        return probs[0].cpu().numpy() if probs.dim() == 3 else probs.cpu().numpy()
    return torch.softmax(logits, dim=0).cpu().numpy()


def _save_mask(
    mask: np.ndarray, path: Path, fmt: str, probability: np.ndarray | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "npy":
        np.save(path.with_suffix(".npy"), mask)
    elif fmt == "h5":
        import h5py

        with h5py.File(path.with_suffix(".h5"), "w") as handle:
            handle.create_dataset("mask", data=mask.astype(np.uint8), compression="gzip")
            if probability is not None:
                handle.create_dataset(
                    "prob", data=probability.astype(np.float32), compression="gzip"
                )
    elif fmt == "geotiff":
        try:
            import rasterio
            from rasterio.transform import from_origin
        except ImportError as exc:
            raise ImportError("predict.save_format='geotiff' requires rasterio") from exc
        with rasterio.open(
            path.with_suffix(".tif"), "w", driver="GTiff",
            height=mask.shape[0], width=mask.shape[1], count=1, dtype="uint8",
            transform=from_origin(0, 0, 1, 1),
        ) as dst:
            dst.write(mask.astype(np.uint8), 1)
    else:  # png
        from matplotlib import pyplot as plt

        plt.imsave(path.with_suffix(".png"), mask.astype(np.uint8), cmap="gray", vmin=0, vmax=1)


@torch.no_grad()
def predict(
    cfg,
    checkpoint: str | Path,
    source: str | None,
    output_dir: str | Path,
    device: torch.device,
    datamodule: Any | None = None,
) -> dict[str, Any]:
    """Run inference over a file, directory or glob and write masks to ``output_dir``."""
    logger = get_logger()
    model, ckpt_cfg, state = load_model_from_checkpoint(checkpoint, device)

    # The checkpoint's data section is authoritative: the channel recipe and the
    # normalisation statistics must match what the weights were trained on.
    data_cfg = ckpt_cfg.data
    num_classes = int(data_cfg.num_classes)
    builder = ChannelBuilder(data_cfg.channels, data_cfg.band_roles)
    normalizer = Normalizer.from_state_dict(state.get("normalizer") or {"mode": "none"})

    threshold = cfg.eval.get("threshold", 0.5)
    if bool(cfg.eval.get("tune_threshold")) and state.get("best_threshold") is not None:
        threshold = float(state["best_threshold"])
        logger.info("Using the validation-tuned threshold %.3f from the checkpoint", threshold)
    threshold = float(threshold)

    from data.datamodule import LandslideDataModule

    module = datamodule or LandslideDataModule(ckpt_cfg)
    module.channel_builder = builder
    module.normalizer = normalizer
    dataset: LandslideDataset = module.predict_dataset(source or cfg.predict.get("input"))
    logger.info("Predicting on %d input(s)", len(dataset))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_format = str(cfg.predict.save_format)
    save_probability = bool(cfg.predict.save_probability)
    use_tta = bool(cfg.eval.tta)
    window_cfg = cfg.predict.sliding_window
    use_window = bool(window_cfg.enabled)

    records: list[dict[str, Any]] = []
    scored: list[dict[str, float]] = []

    if use_window:
        for index in range(len(dataset)):
            sample = dataset[index]
            logits = sliding_window_inference(
                model, sample["image"],
                window=int(window_cfg.window),
                overlap=float(window_cfg.overlap),
                batch_size=int(window_cfg.batch_size),
                num_classes=num_classes,
                use_tta=use_tta,
                device=device,
            )
            records.append(
                _emit(sample, logits, num_classes, threshold, output_dir, save_format,
                      save_probability, scored)
            )
    else:
        loader = DataLoader(
            dataset,
            batch_size=int(cfg.loader.batch_size),
            shuffle=False,
            num_workers=int(cfg.loader.num_workers),
            pin_memory=torch.cuda.is_available(),
        )
        amp_enabled = bool(cfg.train.amp) and device.type == "cuda"
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = (tta_logits(model, images) if use_tta else model(images)).float()
            for i in range(images.shape[0]):
                sample = {"id": batch["id"][i], "image": images[i]}
                if "mask" in batch:
                    sample["mask"] = batch["mask"][i]
                records.append(
                    _emit(
                        sample, logits[i], num_classes, threshold, output_dir,
                        save_format, save_probability, scored,
                    )
                )

    summary: dict[str, Any] = {
        "count": len(records),
        "threshold": threshold,
        "output_dir": str(output_dir),
        "records": records,
    }
    if scored:  # labels were available, so report accuracy too
        summary["metrics"] = {
            key: float(np.mean([s[key] for s in scored])) for key in scored[0]
        }
        logger.info("Mean per-image metrics: %s",
                    {k: round(v, 4) for k, v in summary["metrics"].items()})
    logger.info("Wrote %d prediction(s) to %s", len(records), output_dir)
    return summary


def _emit(
    sample: Mapping[str, Any],
    logits: torch.Tensor,
    num_classes: int,
    threshold: float,
    output_dir: Path,
    save_format: str,
    save_probability: bool,
    scored: list[dict[str, float]],
) -> dict[str, Any]:
    """Threshold one prediction, write it out and record its statistics."""
    probability = _to_probability(logits, num_classes)
    mask = (
        (probability > threshold).astype(np.uint8)
        if num_classes == 1
        else probability.argmax(0).astype(np.uint8)
    )

    sample_id = str(sample["id"])
    _save_mask(mask, output_dir / f"{sample_id}_mask", save_format,
               probability if save_probability else None)
    if save_probability and save_format in {"png", "npy"}:
        np.save(output_dir / f"{sample_id}_prob.npy", probability.astype(np.float32))

    record: dict[str, Any] = {
        "id": sample_id,
        "positive_pixels": int(mask.sum()),
        "positive_fraction": float(mask.mean()),
    }
    if "mask" in sample:
        target = sample["mask"]
        target = target.cpu().numpy() if isinstance(target, torch.Tensor) else np.asarray(target)
        target = target[0] if target.ndim == 3 and target.shape[0] == 1 else target
        stats = binary_stats_from_masks(mask, target > 0)
        record.update(stats)
        scored.append(stats)
    return record
