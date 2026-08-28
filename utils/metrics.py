"""Segmentation metrics built on a streaming confusion matrix.

The notebook's metrics were wrong in three separate ways, and all three are the kind
of bug that silently inflates a reported number:

* ``precision(true_positive, false_positive)`` was registered as a Keras metric, so
  it was actually called as ``precision(y_true, y_pred)`` and computed
  ``y_true / (y_true + y_pred)`` elementwise — a meaningless quantity.
* The ``_m`` variants applied ``sigmoid`` to outputs that were already sigmoid
  activations, so ``K.round`` thresholded at an effective probability of ~0.62.
* Keras averages a metric over batches.  For a ratio like IoU, the mean of per-batch
  ratios is not the dataset ratio; batches with no landslide at all contribute a 0/0.

Here counts are accumulated over the whole epoch and the ratios are computed once at
the end, which is the only correct way to report IoU/F1 on imbalanced data.
Accuracy is reported but should be ignored: predicting all-background scores ~98%.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch


class ConfusionMatrix:
    """Accumulates a ``(K, K)`` matrix of counts, rows = ground truth, cols = prediction."""

    def __init__(
        self,
        num_classes: int,
        device: torch.device | str = "cpu",
        ignore_index: int | None = None,
    ):
        # Binary tasks are stored as a 2x2 matrix so one code path serves both cases.
        self.num_classes = 2 if num_classes == 1 else int(num_classes)
        self.binary = num_classes == 1
        self.ignore_index = ignore_index
        self.device = torch.device(device)
        self.matrix = torch.zeros(
            self.num_classes, self.num_classes, dtype=torch.float64, device=self.device
        )

    def reset(self) -> None:
        self.matrix.zero_()

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """``preds`` are hard class indices (or a binary 0/1 map), same shape as targets."""
        preds = preds.detach().to(self.device).reshape(-1).long()
        targets = targets.detach().to(self.device).reshape(-1).long()
        if preds.shape != targets.shape:
            raise ValueError(f"Shape mismatch: preds {preds.shape} vs targets {targets.shape}")

        keep = (targets >= 0) & (targets < self.num_classes)
        if self.ignore_index is not None:
            keep &= targets != self.ignore_index
        preds, targets = preds[keep], targets[keep]
        if preds.numel() == 0:
            return
        # Single bincount over the flattened (truth, pred) pair index — one kernel,
        # no Python loop over classes.
        index = targets * self.num_classes + preds
        counts = torch.bincount(index, minlength=self.num_classes**2)
        self.matrix += counts.reshape(self.num_classes, self.num_classes).to(self.matrix.dtype)

    # -- derived quantities ---------------------------------------------
    @property
    def tp(self) -> torch.Tensor:
        return self.matrix.diag()

    @property
    def fp(self) -> torch.Tensor:
        return self.matrix.sum(0) - self.tp

    @property
    def fn(self) -> torch.Tensor:
        return self.matrix.sum(1) - self.tp

    def per_class(self, eps: float = 1e-9) -> dict[str, torch.Tensor]:
        tp, fp, fn = self.tp, self.fp, self.fn
        return {
            "iou": tp / (tp + fp + fn + eps),
            "dice": 2 * tp / (2 * tp + fp + fn + eps),   # identical to F1 for a set
            "precision": tp / (tp + fp + eps),
            "recall": tp / (tp + fn + eps),
        }

    def compute(self, prefix: str = "") -> dict[str, float]:
        """Scalar metrics.

        For a binary task the reported precision/recall/F1/IoU are those of the
        **positive (landslide) class** — the background class is uninformative at 98%
        prevalence.  ``miou`` is the mean over both classes, matching the convention
        used by the Landslide4Sense benchmark.
        """
        stats = self.per_class()
        total = self.matrix.sum()
        accuracy = float(self.tp.sum() / total) if total > 0 else 0.0
        support = self.matrix.sum(1)
        present = support > 0

        if self.binary:
            k = 1  # positive class
            out = {
                "iou": float(stats["iou"][k]),
                "dice": float(stats["dice"][k]),
                "f1": float(stats["dice"][k]),
                "precision": float(stats["precision"][k]),
                "recall": float(stats["recall"][k]),
                "miou": float(stats["iou"][present].mean()) if present.any() else 0.0,
                "accuracy": accuracy,
            }
        else:
            out = {
                "miou": float(stats["iou"][present].mean()) if present.any() else 0.0,
                "dice": float(stats["dice"][present].mean()) if present.any() else 0.0,
                "f1": float(stats["dice"][present].mean()) if present.any() else 0.0,
                "precision": float(stats["precision"][present].mean()) if present.any() else 0.0,
                "recall": float(stats["recall"][present].mean()) if present.any() else 0.0,
                "accuracy": accuracy,
            }
            out["iou"] = out["miou"]
            for c in range(self.num_classes):
                out[f"iou_class{c}"] = float(stats["iou"][c])
        return {f"{prefix}{k}": v for k, v in out.items()}

    def to_numpy(self) -> np.ndarray:
        return self.matrix.cpu().numpy()


class MetricTracker:
    """Epoch-level metric accumulation for one split.

    Holds a confusion matrix at the fixed decision threshold plus, optionally, one
    matrix per candidate threshold so the operating point can be tuned in the same
    pass over validation instead of re-running inference for every threshold.
    """

    def __init__(
        self,
        num_classes: int = 1,
        threshold: float = 0.5,
        device: torch.device | str = "cpu",
        ignore_index: int | None = None,
        threshold_grid: Sequence[float] | None = None,
    ):
        self.num_classes = num_classes
        self.threshold = threshold
        self.ignore_index = ignore_index
        self.device = torch.device(device)
        self.confusion = ConfusionMatrix(num_classes, device, ignore_index)
        self.threshold_grid = list(threshold_grid or [])
        self.threshold_confusions = [
            ConfusionMatrix(num_classes, device, ignore_index) for _ in self.threshold_grid
        ]

    def reset(self) -> None:
        self.confusion.reset()
        for confusion in self.threshold_confusions:
            confusion.reset()

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """Feed a batch of **logits** (never activated outputs) and its targets."""
        if self.num_classes == 1:
            probs = torch.sigmoid(logits.detach().float())
            if probs.dim() == 4 and probs.shape[1] == 1:
                probs = probs[:, 0]
            target = targets.detach().float()
            if target.dim() == 4 and target.shape[1] == 1:
                target = target[:, 0]
            self.confusion.update((probs > self.threshold).long(), target.long())
            for value, confusion in zip(self.threshold_grid, self.threshold_confusions):
                confusion.update((probs > value).long(), target.long())
        else:
            preds = logits.detach().argmax(dim=1)
            self.confusion.update(preds, targets.detach())
            for confusion in self.threshold_confusions:
                confusion.update(preds, targets.detach())

    def compute(self, prefix: str = "") -> dict[str, float]:
        return self.confusion.compute(prefix)

    def best_threshold(self, key: str = "f1") -> tuple[float, dict[str, float]]:
        """Threshold on the grid maximising ``key``.

        Landslide segmentation almost never peaks at 0.5: with ``pos_weight`` in the
        loss the probability distribution shifts, and the F1-optimal cut is typically
        0.3-0.7.  Tuning it on validation is free accuracy.
        """
        if not self.threshold_grid:
            return self.threshold, self.compute()
        scored = [
            (confusion.compute().get(key, 0.0), value, confusion.compute())
            for value, confusion in zip(self.threshold_grid, self.threshold_confusions)
        ]
        score, value, metrics = max(scored, key=lambda item: item[0])
        return float(value), metrics

    def threshold_sweep(self, key: str = "f1") -> list[tuple[float, float]]:
        return [
            (float(value), confusion.compute().get(key, 0.0))
            for value, confusion in zip(self.threshold_grid, self.threshold_confusions)
        ]


def make_threshold_grid(spec: Sequence[float] | None) -> list[float]:
    """``[start, stop, num]`` -> a list of thresholds; ``None`` -> empty."""
    if not spec:
        return []
    start, stop, num = float(spec[0]), float(spec[1]), int(spec[2])
    return [round(float(v), 4) for v in np.linspace(start, stop, max(num, 1))]


@torch.no_grad()
def binary_stats_from_masks(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Convenience metrics for two already-thresholded numpy masks."""
    pred_b = pred.astype(bool)
    target_b = target.astype(bool)
    tp = float(np.logical_and(pred_b, target_b).sum())
    fp = float(np.logical_and(pred_b, ~target_b).sum())
    fn = float(np.logical_and(~pred_b, target_b).sum())
    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return {
        "iou": tp / (tp + fp + fn + eps),
        "dice": 2 * tp / (2 * tp + fp + fn + eps),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall + eps),
    }


def summarize(metrics: Mapping[str, float], keys: Sequence[str] | None = None) -> str:
    keys = keys or ["iou", "dice", "f1", "precision", "recall", "miou", "accuracy"]
    parts = [f"{k}={metrics[k]:.4f}" for k in keys if k in metrics]
    return "  ".join(parts)
