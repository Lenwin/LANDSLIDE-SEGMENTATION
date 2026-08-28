"""Losses for heavily imbalanced segmentation.

Landslide pixels are roughly 2% of Landslide4Sense, so the loss is where most of the
accuracy lives.  Fixes relative to the notebook's ``dice_loss``:

1. **No double activation.** Losses consume logits and apply the activation exactly
   once.  The Keras model already ended in ``sigmoid`` and the loss applied
   ``tf.math.sigmoid`` again, squashing every prediction into ``[0.5, 0.73]``.
2. **Per-image reduction.** The notebook summed the numerator and denominator over
   the whole batch, so one large landslide could mask sixteen missed small ones.
   ``per_image=True`` computes Dice per sample and averages.
3. **A smoothing term.** ``1 - 2*0/0`` is NaN for an all-background batch; the
   ``smooth`` constant makes an empty prediction on an empty target score perfectly
   instead of poisoning the gradient.
4. **Numerically safe under AMP.** Every soft-set loss upcasts to fp32 before the
   division, because fp16 sums over 128x128x16 pixels overflow.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


def _flatten(x: torch.Tensor) -> torch.Tensor:
    """(N, C, H, W) -> (N, C*H*W); keeps the sample axis for per-image reduction."""
    return x.reshape(x.shape[0], -1)


def _prepare(
    logits: torch.Tensor, targets: torch.Tensor, num_classes: int, ignore_index: int | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return probabilities, one-hot/float targets and a validity mask, all fp32."""
    logits = logits.float()
    if num_classes == 1:
        probs = torch.sigmoid(logits)
        targets = targets.float()
        if targets.dim() == logits.dim() - 1:
            targets = targets.unsqueeze(1)
        valid = None
        if ignore_index is not None:
            valid = (targets != ignore_index).float()
            targets = targets * valid
    else:
        probs = torch.softmax(logits, dim=1)
        if targets.dim() == logits.dim():          # already one-hot
            targets_1h = targets.float()
            valid = None
        else:
            valid_mask = (
                torch.ones_like(targets, dtype=torch.bool)
                if ignore_index is None
                else targets != ignore_index
            )
            safe = torch.where(valid_mask, targets, torch.zeros_like(targets))
            targets_1h = F.one_hot(safe.long(), num_classes).permute(0, 3, 1, 2).float()
            valid = valid_mask.unsqueeze(1).float()
            targets_1h = targets_1h * valid
        targets = targets_1h
    return probs, targets, valid


class SoftDiceLoss(nn.Module):
    """``1 - (2|X∩Y| + s) / (|X| + |Y| + s)`` on soft probabilities."""

    def __init__(
        self,
        num_classes: int = 1,
        smooth: float = 1.0,
        per_image: bool = True,
        ignore_index: int | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.per_image = per_image
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs, target, valid = _prepare(logits, targets, self.num_classes, self.ignore_index)
        if valid is not None:
            probs = probs * valid
        if self.per_image:
            probs, target = _flatten(probs), _flatten(target)
            dims: tuple[int, ...] = (1,)
        else:
            dims = tuple(range(probs.dim()))
        intersection = (probs * target).sum(dims)
        cardinality = probs.sum(dims) + target.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class TverskyLoss(nn.Module):
    """Dice generalised so false negatives can be punished harder than false positives.

    ``beta > alpha`` raises recall, which is what a landslide-detection product wants:
    a missed slide is far more costly than a false alarm.  ``gamma > 1`` turns this
    into Focal Tversky, concentrating gradient on the examples still being got wrong.
    """

    def __init__(
        self,
        num_classes: int = 1,
        alpha: float = 0.3,
        beta: float = 0.7,
        gamma: float = 1.0,
        smooth: float = 1.0,
        per_image: bool = True,
        ignore_index: int | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.smooth = smooth
        self.per_image = per_image
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs, target, valid = _prepare(logits, targets, self.num_classes, self.ignore_index)
        if valid is not None:
            probs = probs * valid
        if self.per_image:
            probs, target = _flatten(probs), _flatten(target)
            dims: tuple[int, ...] = (1,)
        else:
            dims = tuple(range(probs.dim()))
        tp = (probs * target).sum(dims)
        fp = (probs * (1 - target)).sum(dims)
        fn = ((1 - probs) * target).sum(dims)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        loss = 1.0 - tversky
        if self.gamma != 1.0:
            loss = loss.clamp_min(1e-7) ** self.gamma
        return loss.mean()


class FocalLoss(nn.Module):
    """Down-weights easy background pixels by ``(1 - p_t)**gamma``.

    Built on ``binary_cross_entropy_with_logits`` rather than an explicit sigmoid so
    it stays stable in mixed precision.
    """

    def __init__(
        self,
        num_classes: int = 1,
        alpha: float = 0.25,
        gamma: float = 2.0,
        ignore_index: int | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.alpha, self.gamma = alpha, gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        if self.num_classes == 1:
            target = targets.float()
            if target.dim() == logits.dim() - 1:
                target = target.unsqueeze(1)
            valid = (
                torch.ones_like(target)
                if self.ignore_index is None
                else (target != self.ignore_index).float()
            )
            target = target * valid
            ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            p_t = torch.exp(-ce)                      # == p if y==1 else 1-p
            alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
            loss = alpha_t * (1 - p_t) ** self.gamma * ce
            return (loss * valid).sum() / valid.sum().clamp_min(1.0)

        ce = F.cross_entropy(
            logits,
            targets.long(),
            reduction="none",
            ignore_index=self.ignore_index if self.ignore_index is not None else -100,
        )
        p_t = torch.exp(-ce)
        loss = self.alpha * (1 - p_t) ** self.gamma * ce
        valid = (
            torch.ones_like(ce)
            if self.ignore_index is None
            else (targets != self.ignore_index).float()
        )
        return (loss * valid).sum() / valid.sum().clamp_min(1.0)


class WeightedBCELoss(nn.Module):
    """``BCEWithLogits`` with ``pos_weight`` for the foreground class.

    ``pos_weight = n_negative / n_positive`` (about 45 here) rebalances the gradient
    so the model cannot win by predicting all background.
    """

    def __init__(self, pos_weight: float | None = None, ignore_index: int | None = None):
        super().__init__()
        self.ignore_index = ignore_index
        self.register_buffer(
            "pos_weight",
            None if pos_weight is None else torch.tensor([float(pos_weight)]),
            persistent=False,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        target = targets.float()
        if target.dim() == logits.dim() - 1:
            target = target.unsqueeze(1)
        valid = (
            torch.ones_like(target)
            if self.ignore_index is None
            else (target != self.ignore_index).float()
        )
        target = target * valid
        pos_weight = None if self.pos_weight is None else self.pos_weight.to(logits.device)
        loss = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=pos_weight, reduction="none"
        )
        return (loss * valid).sum() / valid.sum().clamp_min(1.0)


class CrossEntropyLoss(nn.Module):
    """Multi-class CE with optional per-class weights."""

    def __init__(self, weight: torch.Tensor | None = None, ignore_index: int = 255):
        super().__init__()
        self.register_buffer("weight", weight, persistent=False)
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weight = None if self.weight is None else self.weight.to(logits.device)
        return F.cross_entropy(
            logits.float(), targets.long(), weight=weight, ignore_index=self.ignore_index
        )


class CombinedLoss(nn.Module):
    """Weighted sum of named components, reported individually for diagnosis.

    BCE (or CE) supplies a well-conditioned pixel-wise gradient everywhere; Dice
    optimises the overlap statistic that is actually reported.  Using either alone is
    a common cause of a model whose loss falls while its IoU does not.
    """

    def __init__(self, losses: Mapping[str, nn.Module], weights: Mapping[str, float]):
        super().__init__()
        self.losses = nn.ModuleDict(dict(losses))
        self.weights = {k: float(v) for k, v in weights.items()}
        self.last_components: dict[str, float] = {}

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        total = logits.new_zeros((), dtype=torch.float32)
        components: dict[str, float] = {}
        for name, module in self.losses.items():
            value = module(logits, targets)
            components[name] = float(value.detach())
            total = total + self.weights.get(name, 1.0) * value
        self.last_components = components
        return total


def build_loss(cfg, pos_weight: float | None = None, class_weights: Any = None) -> nn.Module:
    """Instantiate ``config.loss``.

    ``pos_weight`` is resolved by the caller: ``loss.pos_weight: auto`` becomes the
    measured ``neg/pos`` ratio of the train split, clamped by ``pos_weight_cap``
    because an uncapped weight of several hundred makes fp16 gradients explode.
    """
    loss_cfg = cfg.loss
    num_classes = int(cfg.data.num_classes)
    ignore_index = cfg.data.get("ignore_index")
    name = str(loss_cfg.name).lower()
    smooth = float(loss_cfg.dice_smooth)
    per_image = bool(loss_cfg.per_image_dice)
    focal_cfg = loss_cfg.focal
    tversky_cfg = loss_cfg.tversky

    def dice() -> nn.Module:
        return SoftDiceLoss(num_classes, smooth, per_image, ignore_index)

    def bce() -> nn.Module:
        return WeightedBCELoss(pos_weight, ignore_index)

    def cross_entropy() -> nn.Module:
        weight = (
            None
            if class_weights is None
            else torch.as_tensor(class_weights, dtype=torch.float32)
        )
        return CrossEntropyLoss(weight, int(ignore_index if ignore_index is not None else 255))

    if name == "dice":
        return dice()
    if name == "bce":
        return bce()
    if name == "ce":
        return cross_entropy()
    if name == "focal":
        return FocalLoss(num_classes, float(focal_cfg.alpha), float(focal_cfg.gamma), ignore_index)
    if name in {"tversky", "focal_tversky"}:
        gamma = float(tversky_cfg.gamma) if name == "focal_tversky" else 1.0
        return TverskyLoss(
            num_classes,
            float(tversky_cfg.alpha),
            float(tversky_cfg.beta),
            gamma,
            smooth,
            per_image,
            ignore_index,
        )
    if name == "bce_dice":
        w = float(loss_cfg.bce_weight)
        return CombinedLoss({"bce": bce(), "dice": dice()}, {"bce": w, "dice": 1.0 - w})
    if name == "ce_dice":
        w = float(loss_cfg.bce_weight)
        return CombinedLoss(
            {"ce": cross_entropy(), "dice": dice()}, {"ce": w, "dice": 1.0 - w}
        )
    if name == "focal_dice":
        w = float(loss_cfg.bce_weight)
        focal = FocalLoss(num_classes, float(focal_cfg.alpha), float(focal_cfg.gamma), ignore_index)
        return CombinedLoss({"focal": focal, "dice": dice()}, {"focal": w, "dice": 1.0 - w})
    raise ValueError(f"Unknown loss.name: {name!r}")


def resolve_pos_weight(cfg, positive_ratio: float) -> float | None:
    """Turn ``loss.pos_weight`` (``auto`` | float | null) into a number."""
    setting = cfg.loss.get("pos_weight")
    if setting is None:
        return None
    if isinstance(setting, str):
        if setting.lower() != "auto":
            raise ValueError(f"loss.pos_weight must be 'auto', a number or null, got {setting!r}")
        if positive_ratio <= 0:
            return None
        cap = float(cfg.loss.get("pos_weight_cap") or float("inf"))
        return float(min((1.0 - positive_ratio) / positive_ratio, cap))
    return float(setting)
