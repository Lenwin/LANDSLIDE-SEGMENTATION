"""Augmentations for multi-spectral segmentation patches.

The original notebooks trained without any augmentation on 3,799 patches, which is
the main reason a 2 M-parameter U-Net overfits within a handful of epochs.

Two backends are provided behind one interface:

* ``albumentations`` when installed — richer geometric ops (shift/scale/rotate,
  elastic) with correct nearest-neighbour mask handling.
* a numpy fallback otherwise — flips, 90-degree rotations, transpose, gaussian
  noise and gain/offset, which covers the transforms that actually matter here.

Both operate on ``(C, H, W)`` float arrays *after* normalisation.  Photometric ops
are deliberately restrained: colour jitter designed for 8-bit sRGB is meaningless
on surface reflectance, slope and elevation channels, so brightness/contrast is
applied as a single multiplicative gain plus offset across all bands, and noise is
expressed in normalised units.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np

try:  # pragma: no cover - optional dependency
    import albumentations as A

    _HAS_ALBUMENTATIONS = True
except Exception:  # pragma: no cover
    A = None
    _HAS_ALBUMENTATIONS = False


TransformFn = Callable[[np.ndarray, np.ndarray | None], tuple[np.ndarray, np.ndarray | None]]


def albumentations_available() -> bool:
    return _HAS_ALBUMENTATIONS


# --------------------------------------------------------------------------- #
# numpy backend
# --------------------------------------------------------------------------- #
class NumpyAugment:
    """Dependency-free geometric + light photometric augmentation.

    All geometric ops are lossless (flips / 90-degree rotations / transpose), so no
    interpolation artefacts are introduced into the slope and elevation channels.
    """

    def __init__(self, cfg: Mapping[str, Any], train: bool = True):
        self.train = train
        self.p_hflip = float(cfg.get("hflip", 0.0) or 0.0)
        self.p_vflip = float(cfg.get("vflip", 0.0) or 0.0)
        self.p_rot90 = float(cfg.get("rot90", 0.0) or 0.0)
        self.p_transpose = float(cfg.get("transpose", 0.0) or 0.0)
        noise = cfg.get("gauss_noise") or {}
        self.p_noise = float(noise.get("p", 0.0) or 0.0)
        self.noise_std = float(noise.get("std", 0.02) or 0.02)
        bc = cfg.get("brightness_contrast") or {}
        self.p_bc = float(bc.get("p", 0.0) or 0.0)
        self.bc_factor = float(bc.get("factor", 0.1) or 0.1)

    def __call__(self, image: np.ndarray, mask: np.ndarray | None):
        if not self.train:
            return image, mask
        rng = np.random

        if rng.rand() < self.p_hflip:
            image = image[:, :, ::-1]
            mask = None if mask is None else mask[:, ::-1]
        if rng.rand() < self.p_vflip:
            image = image[:, ::-1, :]
            mask = None if mask is None else mask[::-1, :]
        if rng.rand() < self.p_rot90:
            k = int(rng.randint(1, 4))
            image = np.rot90(image, k, axes=(1, 2))
            mask = None if mask is None else np.rot90(mask, k, axes=(0, 1))
        if rng.rand() < self.p_transpose:
            image = image.transpose(0, 2, 1)
            mask = None if mask is None else mask.T

        image = np.ascontiguousarray(image, dtype=np.float32)
        mask = None if mask is None else np.ascontiguousarray(mask)

        if self.p_bc and rng.rand() < self.p_bc:
            gain = 1.0 + rng.uniform(-self.bc_factor, self.bc_factor)
            offset = rng.uniform(-self.bc_factor, self.bc_factor)
            image = image * gain + offset
        if self.p_noise and rng.rand() < self.p_noise:
            image = image + rng.normal(0.0, self.noise_std, image.shape).astype(np.float32)

        return image.astype(np.float32, copy=False), mask


# --------------------------------------------------------------------------- #
# albumentations backend
# --------------------------------------------------------------------------- #
class AlbumentationsAugment:
    """Wraps an albumentations pipeline, handling the HWC<->CHW conversion.

    Albumentations works on ``(H, W, C)`` and supports an arbitrary channel count for
    geometric transforms, which is what makes it usable on 6- or 14-band inputs.
    """

    def __init__(self, cfg: Mapping[str, Any], train: bool = True):
        if not _HAS_ALBUMENTATIONS:  # pragma: no cover - guarded by build_transforms
            raise ImportError("albumentations is not installed")
        self.train = train
        self.pipeline = self._build(cfg) if train else None

    @staticmethod
    def _build(cfg: Mapping[str, Any]):
        ops: list[Any] = []
        if cfg.get("hflip"):
            ops.append(A.HorizontalFlip(p=float(cfg["hflip"])))
        if cfg.get("vflip"):
            ops.append(A.VerticalFlip(p=float(cfg["vflip"])))
        if cfg.get("rot90"):
            ops.append(A.RandomRotate90(p=float(cfg["rot90"])))
        if cfg.get("transpose"):
            ops.append(A.Transpose(p=float(cfg["transpose"])))

        ssr = cfg.get("shift_scale_rotate") or {}
        if float(ssr.get("p", 0) or 0) > 0:
            ops.append(
                A.ShiftScaleRotate(
                    shift_limit=float(ssr.get("shift", 0.0625)),
                    scale_limit=float(ssr.get("scale", 0.15)),
                    rotate_limit=int(ssr.get("rotate", 30)),
                    border_mode=0,      # constant padding, no mirrored terrain
                    value=0,
                    mask_value=0,
                    p=float(ssr["p"]),
                )
            )
        elastic = cfg.get("elastic") or {}
        if float(elastic.get("p", 0) or 0) > 0:
            ops.append(
                A.ElasticTransform(
                    alpha=float(elastic.get("alpha", 30)),
                    sigma=float(elastic.get("sigma", 5)),
                    border_mode=0,
                    p=float(elastic["p"]),
                )
            )
        crop = cfg.get("random_crop")
        if crop:
            ops.append(A.RandomCrop(height=int(crop), width=int(crop), p=1.0))
        return A.Compose(ops) if ops else None

    def __call__(self, image: np.ndarray, mask: np.ndarray | None):
        if not self.train or self.pipeline is None:
            return image, mask
        hwc = np.ascontiguousarray(np.transpose(image, (1, 2, 0)))
        if mask is None:
            out = self.pipeline(image=hwc)
            aug_mask = None
        else:
            out = self.pipeline(image=hwc, mask=np.ascontiguousarray(mask))
            aug_mask = np.ascontiguousarray(out["mask"])
        aug = np.ascontiguousarray(np.transpose(out["image"], (2, 0, 1)), dtype=np.float32)

        # Photometric ops stay in the numpy backend: they are channel-count agnostic
        # and albumentations' versions assume image-like dynamic ranges.
        return aug, aug_mask


class ComposeTransforms:
    """Chain transforms that all share the ``(image, mask) -> (image, mask)`` signature."""

    def __init__(self, transforms: list[TransformFn]):
        self.transforms = [t for t in transforms if t is not None]

    def __call__(self, image: np.ndarray, mask: np.ndarray | None):
        for transform in self.transforms:
            image, mask = transform(image, mask)
        return image, mask


def build_transforms(cfg: Mapping[str, Any], train: bool) -> TransformFn | None:
    """Build the train or validation transform from ``config.augment``.

    Validation and test always get ``None`` — evaluating on augmented data makes the
    reported metrics depend on the RNG.
    """
    if not train or not cfg.get("enabled", True):
        return None

    backend = str(cfg.get("backend", "auto")).lower()
    if backend == "albumentations" and not _HAS_ALBUMENTATIONS:
        raise ImportError(
            "augment.backend='albumentations' but the package is not installed "
            "(pip install albumentations), or set augment.backend='numpy'."
        )
    use_albumentations = _HAS_ALBUMENTATIONS and backend in {"auto", "albumentations"}

    photometric = NumpyAugment(
        {
            "hflip": 0.0,
            "vflip": 0.0,
            "rot90": 0.0,
            "transpose": 0.0,
            "gauss_noise": cfg.get("gauss_noise"),
            "brightness_contrast": cfg.get("brightness_contrast"),
        },
        train=True,
    )
    if use_albumentations:
        return ComposeTransforms([AlbumentationsAugment(cfg, train=True), photometric])
    return NumpyAugment(cfg, train=True)
