"""Evaluation: dataset-level IoU/mIoU, Dice/F1, precision, recall and threshold tuning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.common import AverageMeter, get_logger
from utils.metrics import MetricTracker, make_threshold_grid, summarize


@torch.no_grad()
def tta_logits(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Average logits over the 4 flip/transpose symmetries of the input.

    Landslide patches have no canonical orientation, so the model should be
    equivariant to these; averaging over them removes some of the variance it isn't.
    Averaging is done in **logit** space, which is the correct place for a
    log-odds ensemble.
    """
    outputs = [model(images)]
    outputs.append(torch.flip(model(torch.flip(images, dims=[-1])), dims=[-1]))
    outputs.append(torch.flip(model(torch.flip(images, dims=[-2])), dims=[-2]))
    outputs.append(torch.flip(model(torch.flip(images, dims=[-1, -2])), dims=[-1, -2]))
    return torch.stack(outputs).mean(0)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    cfg,
    criterion: nn.Module | None = None,
    threshold: float | None = None,
    tune_threshold: bool = False,
    prefix: str = "test/",
    use_tta: bool = False,
    collect_samples: int = 0,
) -> dict[str, Any]:
    """Run a full evaluation pass and return metrics plus optional example batches.

    Metrics are accumulated as counts across the whole split before any ratio is
    taken — averaging per-batch IoU (as the notebook's Keras metrics did) is biased
    whenever batches differ in foreground area, which for landslides they always do.
    """
    logger = get_logger()
    model.eval().to(device)
    num_classes = int(cfg.data.num_classes)
    ignore_index = cfg.data.get("ignore_index")
    threshold = float(cfg.eval.threshold if threshold is None else threshold)
    tune = tune_threshold and num_classes == 1
    grid = make_threshold_grid(cfg.eval.threshold_grid) if tune else []

    tracker = MetricTracker(num_classes, threshold, device, ignore_index, grid)
    loss_meter = AverageMeter()
    samples: list[dict[str, np.ndarray | str]] = []
    amp_enabled = bool(cfg.train.amp) and device.type == "cuda"

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["mask"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp_enabled):
            logits = tta_logits(model, images) if use_tta else model(images)
        logits = logits.float()

        if criterion is not None:
            loss_meter.update(float(criterion(logits, targets).detach()), images.shape[0])
        tracker.update(logits, targets)

        if collect_samples and len(samples) < collect_samples:
            probs = (
                torch.sigmoid(logits)[:, 0]
                if num_classes == 1
                else torch.softmax(logits, 1).argmax(1)
            )
            for i in range(min(images.shape[0], collect_samples - len(samples))):
                samples.append(
                    {
                        "id": batch["id"][i],
                        "image": images[i].cpu().numpy(),
                        "target": targets[i].cpu().numpy(),
                        "prob": probs[i].cpu().numpy(),
                    }
                )

    results: dict[str, Any] = tracker.compute(prefix)
    if criterion is not None:
        results[f"{prefix}loss"] = loss_meter.avg
    results[f"{prefix}threshold"] = threshold
    results["confusion_matrix"] = tracker.confusion.to_numpy().tolist()

    if grid:
        best_threshold, best_metrics = tracker.best_threshold("f1")
        results[f"{prefix}best_threshold"] = best_threshold
        results["threshold_sweep"] = tracker.threshold_sweep("f1")
        for key, value in best_metrics.items():
            results[f"{prefix}{key}@best"] = value
        logger.info(
            "Threshold tuning: best=%.3f (f1=%.4f) vs default=%.2f (f1=%.4f)",
            best_threshold,
            best_metrics.get("f1", 0.0),
            threshold,
            results.get(f"{prefix}f1", 0.0),
        )

    logger.info("%s%s", prefix, summarize({k.replace(prefix, ""): v for k, v in results.items()
                                           if isinstance(v, float)}))
    if samples:
        results["samples"] = samples
    return results


def save_report(results: Mapping[str, Any], path: Path) -> None:
    """Write metrics to JSON, dropping the bulky per-sample arrays."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in results.items() if k != "samples"}
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=float)
    get_logger().info("Wrote evaluation report to %s", path)


def format_report(results: Mapping[str, Any], prefix: str = "test/") -> str:
    """A short human-readable table for the terminal."""
    rows = [
        ("IoU (landslide)", f"{prefix}iou"),
        ("Dice / F1", f"{prefix}f1"),
        ("Precision", f"{prefix}precision"),
        ("Recall", f"{prefix}recall"),
        ("mIoU", f"{prefix}miou"),
        ("Pixel accuracy", f"{prefix}accuracy"),
        ("Loss", f"{prefix}loss"),
    ]
    width = max(len(label) for label, _ in rows)
    lines = ["", "=" * (width + 12), f"{'Metric':<{width}}   Value", "-" * (width + 12)]
    for label, key in rows:
        if key in results:
            lines.append(f"{label:<{width}}   {results[key]:.4f}")
    if f"{prefix}best_threshold" in results:
        lines.append("-" * (width + 12))
        lines.append(f"{'Best threshold':<{width}}   {results[f'{prefix}best_threshold']:.3f}")
        if f"{prefix}f1@best" in results:
            lines.append(f"{'F1 @ best':<{width}}   {results[f'{prefix}f1@best']:.4f}")
    lines.append("=" * (width + 12))
    return "\n".join(lines)
