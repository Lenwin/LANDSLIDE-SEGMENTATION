"""Qualitative visualisation: RGB composites, overlays and error maps.

Rendering multi-spectral data needs care.  The notebook plotted
``imshow(TRAIN_XX[i, :, :, 0:3])`` on values that were inverted (``1 - band/mid``)
and unbounded, so matplotlib silently clipped them and the "RGB image" panel showed a
colour-negative of the scene.  Here the composite is built from the *raw* bands with a
percentile stretch, which is the standard way to display satellite reflectance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")  # file output only; never blocks on a display
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402


def percentile_stretch(band: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    """Scale one band to [0, 1] using percentile clipping (ignores outliers)."""
    band = np.nan_to_num(np.asarray(band, dtype=np.float32))
    lo, hi = np.percentile(band, [low, high])
    if hi - lo < 1e-8:
        return np.zeros_like(band)
    return np.clip((band - lo) / (hi - lo), 0.0, 1.0)


def to_rgb(
    image: np.ndarray, rgb_indices: Sequence[int] = (0, 1, 2), stretch: bool = True
) -> np.ndarray:
    """``(C, H, W)`` -> ``(H, W, 3)`` display composite.

    Falls back to a grey composite when the stack has fewer than three channels.
    """
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"Expected (C, H, W), got {image.shape}")
    if image.shape[0] < 3:
        band = percentile_stretch(image[0]) if stretch else np.clip(image[0], 0, 1)
        return np.stack([band] * 3, axis=-1)
    picked = [image[i] for i in rgb_indices[:3]]
    channels = [percentile_stretch(b) if stretch else np.clip(b, 0, 1) for b in picked]
    return np.stack(channels, axis=-1)


def overlay_mask(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: Sequence[float] = (1.0, 0.2, 0.1),
    alpha: float = 0.45,
) -> np.ndarray:
    """Alpha-blend a binary mask over an RGB composite."""
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0, 1).copy()
    mask = np.asarray(mask).astype(bool)
    tint = np.asarray(color, dtype=np.float32)
    rgb[mask] = (1 - alpha) * rgb[mask] + alpha * tint
    return rgb


def error_map(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """0 = true negative, 1 = true positive, 2 = false positive, 3 = false negative.

    Separating FP from FN is what tells you *how* a model is failing — over-segmenting
    bare rock, or missing the thin tail of a slide.
    """
    prediction = np.asarray(prediction).astype(bool)
    target = np.asarray(target).astype(bool)
    out = np.zeros(prediction.shape, dtype=np.uint8)
    out[prediction & target] = 1
    out[prediction & ~target] = 2
    out[~prediction & target] = 3
    return out


_ERROR_CMAP = ListedColormap(
    [(0.10, 0.10, 0.12), (0.20, 0.80, 0.35), (0.95, 0.75, 0.15), (0.90, 0.20, 0.25)]
)
_ERROR_LABELS = ["true negative", "true positive", "false positive", "false negative"]


def plot_sample(
    image: np.ndarray,
    target: np.ndarray | None,
    probability: np.ndarray | None,
    threshold: float = 0.5,
    rgb_indices: Sequence[int] = (0, 1, 2),
    extra_channels: Mapping[str, int] | None = None,
    title: str = "",
    save_path: Path | str | None = None,
    show_error: bool = True,
) -> plt.Figure:
    """One row of panels: composite, extra bands, ground truth, probability, error map."""
    image = np.asarray(image)
    panels: list[tuple[str, np.ndarray, dict]] = [("RGB composite", to_rgb(image, rgb_indices), {})]

    for name, index in (extra_channels or {}).items():
        if 0 <= index < image.shape[0]:
            panels.append((name, percentile_stretch(image[index]), {"cmap": "viridis"}))

    prediction = None
    if probability is not None:
        probability = np.asarray(probability)
        if probability.ndim == 3:
            probability = probability[0] if probability.shape[0] == 1 else probability.argmax(0)
        prediction = probability > threshold

    if target is not None:
        target = np.asarray(target)
        if target.ndim == 3:
            target = target[0] if target.shape[0] == 1 else target.argmax(0)
        panels.append(("Ground truth", overlay_mask(to_rgb(image, rgb_indices), target > 0,
                                                    (0.15, 0.75, 1.0)), {}))
    if probability is not None:
        panels.append(("Probability", probability, {"cmap": "magma", "vmin": 0, "vmax": 1}))
        panels.append(("Prediction", overlay_mask(to_rgb(image, rgb_indices), prediction), {}))
    if show_error and target is not None and prediction is not None:
        panels.append(("Error map", error_map(prediction, target > 0),
                       {"cmap": _ERROR_CMAP, "vmin": 0, "vmax": 3}))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (name, data, kwargs) in zip(axes, panels):
        ax.imshow(data, **kwargs)
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    if show_error and target is not None and prediction is not None:
        handles = [plt.Line2D([0], [0], marker="s", linestyle="", markersize=8,
                              markerfacecolor=_ERROR_CMAP(i), markeredgecolor="none")
                   for i in range(4)]
        fig.legend(handles, _ERROR_LABELS, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_samples(
    samples: Sequence[Mapping],
    out_dir: Path | str,
    threshold: float = 0.5,
    rgb_indices: Sequence[int] = (0, 1, 2),
    extra_channels: Mapping[str, int] | None = None,
    max_samples: int = 12,
) -> list[Path]:
    """Write one figure per sample collected by ``evaluate(collect_samples=...)``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for sample in list(samples)[:max_samples]:
        path = out_dir / f"{sample['id']}.png"
        plot_sample(
            sample["image"], sample.get("target"), sample.get("prob"),
            threshold=threshold, rgb_indices=rgb_indices, extra_channels=extra_channels,
            title=f"{sample['id']}", save_path=path,
        )
        paths.append(path)
    return paths


def plot_history(history: Sequence[Mapping[str, float]], save_path: Path | str) -> None:
    """Loss and the headline metrics against epoch, in one figure."""
    if not history:
        return
    epochs = [row.get("epoch", i) for i, row in enumerate(history)]
    groups = [
        ("Loss", [("train/loss", "train"), ("val/loss", "val")]),
        ("IoU", [("train/iou", "train"), ("val/iou", "val")]),
        ("F1 / Dice", [("train/f1", "train"), ("val/f1", "val")]),
        ("Precision / Recall", [("val/precision", "precision"), ("val/recall", "recall")]),
    ]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 3.4))
    for ax, (title, series) in zip(np.atleast_1d(axes), groups):
        plotted = False
        for key, label in series:
            values = [row[key] for row in history if key in row]
            if values:
                ax.plot(epochs[: len(values)], values, label=label, linewidth=1.6)
                plotted = True
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
        if plotted:
            ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_sweep(sweep: Sequence[Sequence[float]], save_path: Path | str) -> None:
    """F1 against decision threshold, with the maximum marked."""
    if not sweep:
        return
    thresholds = [float(t) for t, _ in sweep]
    scores = [float(s) for _, s in sweep]
    best = int(np.argmax(scores))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(thresholds, scores, linewidth=1.8)
    ax.scatter([thresholds[best]], [scores[best]], zorder=3)
    ax.annotate(f"{thresholds[best]:.2f} / {scores[best]:.3f}",
                (thresholds[best], scores[best]), textcoords="offset points", xytext=(8, -10),
                fontsize=9)
    ax.set_xlabel("threshold")
    ax.set_ylabel("F1")
    ax.set_title("Validation F1 vs decision threshold", fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
