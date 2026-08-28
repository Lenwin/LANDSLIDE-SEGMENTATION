"""Regression tests, one per bug found in the original notebooks.

Run with::

    pytest tests/ -v

They build a tiny synthetic HDF5 dataset in a temp directory, so no download and no
GPU is required.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataset import ChannelBuilder, LandslideDataset, Normalizer, discover_pairs
from data.transforms import build_transforms
from models.architectures import UNet, build_model
from models.loss import SoftDiceLoss, TverskyLoss, build_loss, resolve_pos_weight
from utils.config import load_config
from utils.metrics import ConfusionMatrix, MetricTracker, binary_stats_from_masks

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


@pytest.fixture(scope="module")
def dataset_root(tmp_path_factory) -> Path:
    """A 12-patch dataset whose filenames trip lexicographic sorting."""
    root = tmp_path_factory.mktemp("data")
    (root / "TrainData" / "img").mkdir(parents=True)
    (root / "TrainData" / "mask").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(1, 13):
        cube = rng.normal(0.3, 0.1, (32, 32, 14)).astype(np.float32)
        mask = np.zeros((32, 32), np.uint8)
        mask[8:16, 8:16] = 1
        # index i is encoded in a band so pairing can be verified numerically
        cube[..., 0] = float(i)
        with h5py.File(root / "TrainData" / "img" / f"image_{i}.h5", "w") as handle:
            handle.create_dataset("img", data=cube)
        with h5py.File(root / "TrainData" / "mask" / f"mask_{i}.h5", "w") as handle:
            handle.create_dataset("mask", data=mask * (i % 2))
    return root


@pytest.fixture
def cfg():
    return load_config(CONFIG)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def test_pairing_survives_lexicographic_filenames(dataset_root):
    """image_10 must pair with mask_10, not with mask_2.

    ``sorted(glob(...))`` orders ``image_10`` before ``image_2``; the notebook relied
    on both sides being wrong in the same way.
    """
    pairs = discover_pairs(
        dataset_root / "TrainData" / "img", dataset_root / "TrainData" / "mask"
    )
    assert len(pairs) == 12
    for pair in pairs:
        image_id = int(pair.image_path.stem.split("_")[1])
        mask_id = int(pair.mask_path.stem.split("_")[1])
        assert image_id == mask_id


def test_missing_mask_raises(dataset_root, tmp_path):
    images = tmp_path / "img"
    masks = tmp_path / "mask"
    images.mkdir()
    masks.mkdir()
    for i in (1, 2, 3):
        (images / f"image_{i}.h5").write_bytes(b"")
    (masks / "mask_1.h5").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="no matching mask"):
        discover_pairs(images, masks)


def test_ndvi_is_finite_on_dead_pixels(cfg):
    """NDVI over a 0/0 pixel must not produce inf or NaN.

    ``np.divide(nir - red, nir + red)`` yields inf there, and the notebook's cleanup
    only checked ``np.isnan``, so infinities reached the network.
    """
    builder = ChannelBuilder(cfg.data.channels, cfg.data.band_roles)
    cube = np.zeros((8, 8, 14), np.float32)
    cube[0, 0, :] = np.nan
    stack = builder(cube)  # every band is zero => every index is 0/0
    assert np.isfinite(stack).all()


def test_channel_recipe_defines_in_channels(cfg):
    builder = ChannelBuilder(cfg.data.channels, cfg.data.band_roles)
    assert len(builder) == 6
    cube = np.random.rand(16, 16, 14).astype(np.float32)
    assert builder(cube).shape == (6, 16, 16)


def test_normalizer_is_not_per_sample(dataset_root, cfg):
    """Two patches with different brightness must keep their relative difference.

    Per-patch max scaling (the notebook's ``1 - band / (band.max() / 2)``) maps every
    patch onto the same range, destroying exactly the radiometric information the
    model needs.
    """
    builder = ChannelBuilder(cfg.data.channels, cfg.data.band_roles)
    pairs = discover_pairs(dataset_root / "TrainData" / "img", dataset_root / "TrainData" / "mask")
    normalizer = Normalizer("dataset", mean=[0.0] * 6, std=[1.0] * 6)
    dataset = LandslideDataset(pairs, builder, normalizer, num_classes=1)
    # band 0 of patch i is the constant i, so the ordering must be preserved
    first = dataset[0]["image"][2].mean()   # band1 sits at recipe position 2
    assert torch.isfinite(first)
    means = [float(dataset[i]["image"].mean()) for i in range(4)]
    assert len(set(np.round(means, 5))) > 1, "normalisation collapsed distinct patches"


def test_augmentation_keeps_mask_aligned(cfg):
    transform = build_transforms(cfg.augment, train=True)
    image = np.zeros((6, 16, 16), np.float32)
    mask = np.zeros((16, 16), np.uint8)
    image[:, 2, 3] = 1.0
    mask[2, 3] = 1
    for _ in range(20):
        aug_image, aug_mask = transform(image.copy(), mask.copy())
        # The marked pixel moves, but image and mask must move together.
        assert aug_mask.sum() == 1
        y, x = np.argwhere(aug_mask == 1)[0]
        assert aug_image[0, y, x] > 0.5


def test_validation_gets_no_augmentation(cfg):
    assert build_transforms(cfg.augment, train=False) is None


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def test_model_outputs_raw_logits():
    """The head must not apply sigmoid.

    The Keras model ended in ``activation='sigmoid'`` and the loss applied sigmoid
    again, compressing predictions into ``[0.5, 0.73]``.
    """
    model = UNet(6, 1, base_width=8, depth=2).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 6, 32, 32) * 20)
    assert out.min() < 0.0, "output looks like a probability, not a logit"


def test_model_handles_odd_sizes():
    model = UNet(6, 1, base_width=8, depth=3).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 6, 61, 45)).shape == (1, 1, 61, 45)


def test_build_model_infers_channels(cfg):
    model = build_model(cfg, in_channels=6, out_channels=1)
    with torch.no_grad():
        assert model(torch.randn(1, 6, 64, 64)).shape == (1, 1, 64, 64)


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def test_dice_loss_is_finite_on_empty_masks():
    """An all-background batch must not produce NaN.

    ``1 - 2*0/0`` is NaN; the smoothing term makes a correct empty prediction score 0.
    """
    loss = SoftDiceLoss(smooth=1.0)
    value = loss(torch.full((4, 1, 16, 16), -20.0), torch.zeros(4, 1, 16, 16))
    assert torch.isfinite(value) and float(value) < 1e-3


def test_per_image_dice_differs_from_global():
    """One large correct sample must not hide a small missed one.

    Global-batch Dice (the notebook's) sums numerator and denominator over the whole
    batch, so a big, easy, correctly-segmented region drowns out a small landslide
    that was missed entirely.  Per-image Dice scores the miss at its full weight.
    """
    logits = torch.full((2, 1, 32, 32), -10.0)
    target = torch.zeros(2, 1, 32, 32)
    target[0, :, :24, :] = 1.0        # sample 0: a large region ...
    logits[0, :, :24, :] = 10.0       # ... predicted correctly
    target[1, :, :2, :2] = 1.0        # sample 1: a tiny region, missed entirely

    per_image = float(SoftDiceLoss(per_image=True)(logits, target))
    global_batch = float(SoftDiceLoss(per_image=False)(logits, target))
    assert per_image > 0.4, "the missed sample should cost about half the loss"
    assert global_batch < 0.05, "global batching hides the miss"
    assert per_image > global_batch


def test_tversky_beta_favours_recall():
    """beta > alpha must penalise false negatives more than false positives."""
    target = torch.zeros(1, 1, 16, 16)
    target[..., :8, :] = 1.0
    fn_logits = torch.full((1, 1, 16, 16), -10.0)          # predicts nothing: all FN
    fp_logits = torch.full((1, 1, 16, 16), 10.0)           # predicts everything: all FP
    loss = TverskyLoss(alpha=0.3, beta=0.7)
    assert float(loss(fn_logits, target)) > float(loss(fp_logits, target))


def test_pos_weight_auto_is_capped(cfg):
    assert resolve_pos_weight(cfg, 0.02) == pytest.approx(20.0)      # capped
    cfg.loss.pos_weight_cap = 1000.0
    assert resolve_pos_weight(cfg, 0.02) == pytest.approx(49.0)
    cfg.loss.pos_weight = None
    assert resolve_pos_weight(cfg, 0.02) is None


def test_all_losses_backprop(cfg):
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    target = (torch.rand(2, 1, 16, 16) > 0.95).float()
    for name in ["bce", "dice", "bce_dice", "focal", "tversky", "focal_tversky"]:
        cfg.loss.name = name
        value = build_loss(cfg, pos_weight=20.0)(logits, target)
        assert torch.isfinite(value)
        value.backward(retain_graph=True)
        assert logits.grad is not None and torch.isfinite(logits.grad).all()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_metrics_match_independent_reference():
    torch.manual_seed(0)
    target = (torch.rand(4, 1, 32, 32) > 0.9).float()
    logits = torch.where(
        target > 0, torch.randn(4, 1, 32, 32) + 1.5, torch.randn(4, 1, 32, 32) - 1.5
    )
    tracker = MetricTracker(1, threshold=0.5)
    tracker.update(logits, target)
    got = tracker.compute()
    reference = binary_stats_from_masks(
        (torch.sigmoid(logits) > 0.5).numpy()[:, 0], target.numpy()[:, 0]
    )
    for key in ("iou", "precision", "recall", "f1"):
        assert got[key] == pytest.approx(reference[key], abs=1e-6)


def test_metrics_accumulate_over_batches_not_average():
    """Dataset-level ratios, not the mean of per-batch ratios.

    Feeding two very unbalanced batches separately must give the same answer as
    feeding their concatenation — which per-batch averaging does not.
    """
    a_logits, a_target = torch.full((1, 1, 8, 8), 5.0), torch.ones(1, 1, 8, 8)
    b_logits, b_target = torch.full((1, 1, 8, 8), -5.0), torch.zeros(1, 1, 8, 8)

    split = MetricTracker(1)
    split.update(a_logits, a_target)
    split.update(b_logits, b_target)

    joint = MetricTracker(1)
    joint.update(torch.cat([a_logits, b_logits]), torch.cat([a_target, b_target]))
    assert split.compute() == joint.compute()


def test_threshold_tuning_finds_the_better_operating_point():
    """A model biased towards high probabilities peaks well away from 0.5."""
    target = torch.zeros(2, 1, 32, 32)
    target[..., :8, :] = 1.0
    logits = torch.where(target > 0, torch.full_like(target, 3.0), torch.full_like(target, 0.5))
    tracker = MetricTracker(1, threshold=0.5, threshold_grid=[0.1, 0.5, 0.9])
    tracker.update(logits, target)
    best, metrics = tracker.best_threshold("f1")
    assert best == 0.9
    assert metrics["f1"] > tracker.compute()["f1"]


def test_confusion_matrix_ignores_index():
    confusion = ConfusionMatrix(3, ignore_index=255)
    preds = torch.zeros(4, 4, dtype=torch.long)
    targets = torch.full((4, 4), 255, dtype=torch.long)
    targets[0, 0] = 0
    confusion.update(preds, targets)
    assert confusion.matrix.sum() == 1


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def test_sliding_window_reconstructs_exactly():
    """Cosine-blended tiling of an identity model must return the input."""
    from engine.predict import sliding_window_inference

    class Identity(torch.nn.Module):
        def forward(self, x):
            return x[:, :1]

    model = Identity().eval()
    scene = torch.rand(3, 91, 137)
    out = sliding_window_inference(model, scene, window=32, overlap=0.25,
                                   num_classes=1, device=torch.device("cpu"))
    assert out.shape == (1, 91, 137)
    assert torch.allclose(out[0], scene[0], atol=1e-5)


def test_tta_is_orientation_invariant():
    """Averaging the four flip symmetries must give the same answer for a flipped input."""
    from engine.evaluator import tta_logits

    model = UNet(3, 1, base_width=4, depth=2).eval()
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        a = tta_logits(model, x)
        b = torch.flip(tta_logits(model, torch.flip(x, dims=[-1])), dims=[-1])
    assert torch.allclose(a, b, atol=1e-5)
