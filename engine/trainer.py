"""Training loop: AMP, gradient accumulation, scheduling, checkpointing, early stopping."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.common import (
    AverageMeter,
    CSVLogger,
    amp_dtype,
    count_parameters,
    format_metrics,
    get_logger,
    load_checkpoint,
    save_checkpoint,
    unwrap_model,
)
from utils.metrics import MetricTracker, make_threshold_grid


class EarlyStopping:
    """Stops when the monitored metric has not improved for ``patience`` epochs.

    The notebook used ``patience=2`` on a metric that was itself broken, and never
    restored the best weights, so the model that got saved was rarely the model that
    scored best.  Here the best ``state_dict`` is kept and restored at the end.
    """

    def __init__(self, patience: int = 15, min_delta: float = 1e-4, mode: str = "max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best: float | None = None
        self.counter = 0
        self.should_stop = False

    def is_improvement(self, value: float) -> bool:
        if self.best is None:
            return True
        return (
            value > self.best + self.min_delta
            if self.mode == "max"
            else value < self.best - self.min_delta
        )

    def step(self, value: float) -> bool:
        improved = self.is_improvement(value)
        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.patience > 0 and self.counter >= self.patience:
                self.should_stop = True
        return improved


class ModelEMA:
    """Exponential moving average of weights; often worth ~1 IoU point for free."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.module = copy.deepcopy(unwrap_model(model)).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        source = unwrap_model(model).state_dict()
        for key, value in self.module.state_dict().items():
            new = source[key]
            if value.dtype.is_floating_point:
                value.mul_(self.decay).add_(new.detach(), alpha=1.0 - self.decay)
            else:
                value.copy_(new)


def build_optimizer(cfg, model: nn.Module) -> torch.optim.Optimizer:
    """AdamW with weight decay excluded from norms and biases.

    Decaying BatchNorm scales and biases measurably hurts segmentation; the notebook's
    bare ``'adam'`` applied no decay at all, which is the other extreme.
    """
    train_cfg = cfg.train
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim <= 1 or name.endswith(".bias") else decay).append(param)
    groups = [
        {"params": decay, "weight_decay": float(train_cfg.weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    name = str(train_cfg.optimizer).lower()
    lr = float(train_cfg.lr)
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr)
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=float(train_cfg.momentum), nesterov=True)
    raise ValueError(f"Unknown train.optimizer: {name!r}")


def build_scheduler(cfg, optimizer: torch.optim.Optimizer, steps_per_epoch: int):
    """Return ``(scheduler, step_granularity)`` where granularity is 'epoch' or 'batch'."""
    train_cfg = cfg.train
    name = str(train_cfg.scheduler).lower()
    epochs = int(train_cfg.epochs)

    if name == "none":
        return None, "epoch"
    if name == "plateau":
        return (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=str(train_cfg.monitor_mode),
                factor=float(train_cfg.plateau.factor),
                patience=int(train_cfg.plateau.patience),
                min_lr=float(train_cfg.min_lr),
            ),
            "epoch",
        )
    if name == "step":
        return (
            torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=int(train_cfg.step.size), gamma=float(train_cfg.step.gamma)
            ),
            "epoch",
        )
    if name == "onecycle":
        return (
            torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=float(train_cfg.lr),
                epochs=epochs,
                steps_per_epoch=max(steps_per_epoch, 1),
            ),
            "batch",
        )
    if name == "cosine":
        warmup = int(train_cfg.warmup_epochs or 0)
        min_ratio = float(train_cfg.min_lr) / max(float(train_cfg.lr), 1e-12)

        def lr_lambda(epoch: int) -> float:
            # Linear warmup avoids the large early updates that a randomly
            # initialised decoder produces on top of a pretrained encoder.
            if warmup and epoch < warmup:
                return (epoch + 1) / warmup
            progress = (epoch - warmup) / max(epochs - warmup, 1)
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
            return min_ratio + (1.0 - min_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda), "epoch"
    raise ValueError(f"Unknown train.scheduler: {name!r}")


class Trainer:
    """Owns one training run: loops, AMP, checkpoints, logging and early stopping."""

    def __init__(
        self,
        cfg,
        model: nn.Module,
        criterion: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        device: torch.device,
        run_dir: Path,
        normalizer_state: Mapping[str, Any] | None = None,
    ):
        self.cfg = cfg
        self.device = device
        self.run_dir = Path(run_dir)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger()
        self.normalizer_state = dict(normalizer_state or {})

        self.model = model.to(device)
        if bool(cfg.train.channels_last):
            self.model = self.model.to(memory_format=torch.channels_last)
        self.criterion = criterion.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.optimizer = build_optimizer(cfg, self.model)
        self.accum_steps = max(int(cfg.train.accum_steps), 1)
        steps_per_epoch = max(len(train_loader) // self.accum_steps, 1)
        self.scheduler, self.sched_granularity = build_scheduler(
            cfg, self.optimizer, steps_per_epoch
        )

        self.num_classes = int(cfg.data.num_classes)
        self.ignore_index = cfg.data.get("ignore_index")
        self.threshold = float(cfg.eval.threshold)
        self.threshold_grid = (
            make_threshold_grid(cfg.eval.threshold_grid)
            if bool(cfg.eval.tune_threshold) and self.num_classes == 1
            else []
        )

        # AMP: bf16 needs no GradScaler and cannot overflow; fp16 does.
        self.amp_enabled = bool(cfg.train.amp) and device.type == "cuda"
        self.amp_dtype = amp_dtype(device) if self.amp_enabled else torch.float32
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp_enabled and self.amp_dtype == torch.float16
        )

        self.monitor = str(cfg.train.monitor)
        self.monitor_mode = str(cfg.train.monitor_mode)
        es_cfg = cfg.train.early_stopping
        self.early_stopping = EarlyStopping(
            patience=int(es_cfg.patience) if bool(es_cfg.enabled) else 0,
            min_delta=float(es_cfg.min_delta),
            mode=self.monitor_mode,
        )
        self.grad_clip = float(cfg.train.grad_clip or 0.0)
        self.log_every = int(cfg.train.log_every)

        ema_cfg = cfg.train.ema
        self.ema = ModelEMA(self.model, float(ema_cfg.decay)) if bool(ema_cfg.enabled) else None

        self.start_epoch = 0
        self.best_score = -math.inf if self.monitor_mode == "max" else math.inf
        self.best_threshold = self.threshold
        self.history: list[dict[str, float]] = []
        self.csv_logger = CSVLogger(self.run_dir / "metrics.csv")
        self.writer = self._make_writer()

        if bool(cfg.train.compile):
            try:
                self.model = torch.compile(self.model)
                self.logger.info("torch.compile enabled")
            except Exception as exc:  # pragma: no cover
                self.logger.warning("torch.compile failed (%s); continuing eagerly", exc)

        self.logger.info(
            "Model: %s | %.2f M trainable params | device=%s | amp=%s(%s)",
            cfg.model.arch,
            count_parameters(self.model) / 1e6,
            device,
            self.amp_enabled,
            str(self.amp_dtype).replace("torch.", ""),
        )

    def _make_writer(self):
        if not bool(self.cfg.train.tensorboard):
            return None
        try:
            from torch.utils.tensorboard import SummaryWriter

            return SummaryWriter(log_dir=str(self.run_dir / "tb"))
        except Exception as exc:  # pragma: no cover - optional dependency
            self.logger.warning("TensorBoard unavailable (%s); logging to CSV only", exc)
            return None

    # -- one epoch ------------------------------------------------------
    def train_one_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        loss_meter = AverageMeter()
        component_meters: dict[str, AverageMeter] = {}
        tracker = MetricTracker(self.num_classes, self.threshold, self.device, self.ignore_index)
        start = time.perf_counter()
        num_batches = len(self.train_loader)

        self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(self.train_loader):
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["mask"].to(self.device, non_blocking=True)
            if bool(self.cfg.train.channels_last):
                images = images.to(memory_format=torch.channels_last)

            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                logits = self.model(images)
                loss = self.criterion(logits, targets)
            # Scale so the accumulated gradient equals the mean over the effective batch.
            self.scaler.scale(loss / self.accum_steps).backward()

            if (step + 1) % self.accum_steps == 0 or (step + 1) == num_batches:
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)  # clip real, not scaled, grads
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.ema is not None:
                    self.ema.update(self.model)
                if self.scheduler is not None and self.sched_granularity == "batch":
                    self.scheduler.step()

            batch_size = images.shape[0]
            loss_meter.update(float(loss.detach()), batch_size)
            for name, value in getattr(self.criterion, "last_components", {}).items():
                component_meters.setdefault(name, AverageMeter()).update(value, batch_size)
            tracker.update(logits.detach(), targets)

            if self.log_every and step % self.log_every == 0:
                self.logger.info(
                    "  epoch %d [%4d/%4d] loss=%.4f lr=%.2e",
                    epoch,
                    step,
                    num_batches,
                    loss_meter.avg,
                    self.optimizer.param_groups[0]["lr"],
                )

        metrics = {"train/loss": loss_meter.avg, **tracker.compute("train/")}
        for name, meter in component_meters.items():
            metrics[f"train/loss_{name}"] = meter.avg
        metrics["train/time"] = time.perf_counter() - start
        return metrics

    @torch.no_grad()
    def validate(self, epoch: int) -> dict[str, float]:
        if self.val_loader is None:
            return {}
        model = self.ema.module if self.ema is not None else self.model
        model.eval()
        loss_meter = AverageMeter()
        tracker = MetricTracker(
            self.num_classes, self.threshold, self.device, self.ignore_index, self.threshold_grid
        )
        start = time.perf_counter()

        for batch in self.val_loader:
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["mask"].to(self.device, non_blocking=True)
            if bool(self.cfg.train.channels_last):
                images = images.to(memory_format=torch.channels_last)
            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                logits = model(images)
                loss = self.criterion(logits, targets)
            loss_meter.update(float(loss.detach()), images.shape[0])
            tracker.update(logits.float(), targets)

        metrics = {"val/loss": loss_meter.avg, **tracker.compute("val/")}
        if self.threshold_grid:
            best_threshold, best_metrics = tracker.best_threshold("f1")
            metrics["val/best_threshold"] = best_threshold
            metrics["val/f1_at_best_threshold"] = best_metrics.get("f1", 0.0)
            metrics["val/iou_at_best_threshold"] = best_metrics.get("iou", 0.0)
            self._pending_threshold = best_threshold
        metrics["val/time"] = time.perf_counter() - start
        return metrics

    # -- full run -------------------------------------------------------
    def fit(self) -> dict[str, Any]:
        cfg = self.cfg
        epochs = int(cfg.train.epochs)
        self._maybe_resume()
        self.logger.info("Training for %d epochs (starting at %d)", epochs, self.start_epoch)

        for epoch in range(self.start_epoch, epochs):
            train_metrics = self.train_one_epoch(epoch)
            val_metrics = self.validate(epoch)
            metrics = {"epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"],
                       **train_metrics, **val_metrics}

            if self.scheduler is not None and self.sched_granularity == "epoch":
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(metrics.get(self.monitor, 0.0))
                else:
                    self.scheduler.step()

            score = metrics.get(self.monitor)
            if score is None:
                raise KeyError(
                    f"train.monitor={self.monitor!r} is not among the computed metrics: "
                    f"{sorted(metrics)}"
                )
            improved = self.early_stopping.step(float(score))
            if improved:
                self.best_score = float(score)
                self.best_threshold = getattr(self, "_pending_threshold", self.threshold)
                self._save("best.pt", epoch, metrics)

            if bool(cfg.train.save_last):
                self._save("last.pt", epoch, metrics)

            self.history.append(metrics)
            self.csv_logger.log(metrics)
            self._write_tensorboard(metrics, epoch)
            self.logger.info(
                "epoch %3d/%d | %s | %s%s",
                epoch, epochs - 1,
                format_metrics({k: v for k, v in train_metrics.items() if "time" not in k}),
                format_metrics({k: v for k, v in val_metrics.items() if "time" not in k}),
                "  <- best" if improved else "",
            )

            if self.early_stopping.should_stop:
                self.logger.info(
                    "Early stopping at epoch %d: %s has not improved for %d epochs "
                    "(best %.4f)",
                    epoch,
                    self.monitor,
                    self.early_stopping.patience,
                    self.best_score,
                )
                break

        if self.writer is not None:
            self.writer.close()
        self.logger.info("Best %s = %.4f (checkpoint: %s)", self.monitor, self.best_score,
                         self.ckpt_dir / "best.pt")
        return {"best_score": self.best_score, "best_threshold": self.best_threshold,
                "history": self.history, "checkpoint": str(self.ckpt_dir / "best.pt")}

    def _write_tensorboard(self, metrics: Mapping[str, float], epoch: int) -> None:
        if self.writer is None:
            return
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and key != "epoch":
                self.writer.add_scalar(key, value, epoch)

    def _save(self, name: str, epoch: int, metrics: Mapping[str, float]) -> None:
        """Checkpoints carry the config, the normalisation statistics and the tuned
        threshold, so ``predict`` needs nothing but the ``.pt`` file."""
        payload = {
            "epoch": epoch,
            "model": unwrap_model(self.model).state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "ema": self.ema.module.state_dict() if self.ema is not None else None,
            "best_score": self.best_score,
            "best_threshold": getattr(self, "_pending_threshold", self.threshold),
            "metrics": dict(metrics),
            "config": self.cfg.to_dict(),
            "normalizer": self.normalizer_state,
        }
        save_checkpoint(self.ckpt_dir / name, payload)

    def _maybe_resume(self) -> None:
        resume = self.cfg.train.get("resume")
        if not resume:
            return
        path = self.ckpt_dir / "last.pt" if resume == "auto" else Path(resume)
        if not path.exists():
            if resume == "auto":
                self.logger.info("resume='auto' but %s does not exist; starting fresh", path)
                return
            raise FileNotFoundError(f"train.resume points at a missing file: {path}")

        state = load_checkpoint(path, map_location=self.device)
        unwrap_model(self.model).load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if state.get("scheduler") is not None and self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler") is not None:
            self.scaler.load_state_dict(state["scaler"])
        if self.ema is not None and state.get("ema") is not None:
            self.ema.module.load_state_dict(state["ema"])
        self.start_epoch = int(state.get("epoch", -1)) + 1
        self.best_score = float(state.get("best_score", self.best_score))
        self.early_stopping.best = self.best_score
        self.logger.info(
            "Resumed from %s at epoch %d (best %s=%.4f)",
            path, self.start_epoch, self.monitor, self.best_score,
        )
