# Landslide Semantic Segmentation

A modular, reproducible PyTorch pipeline for landslide detection from multi-spectral
satellite imagery and terrain data. Refactored from the original TensorFlow/Keras
notebooks (`Landslide4Sense.ipynb`, `LandSlide_Prediction.ipynb`, `Visualization.ipynb`).

Built for the [Landslide4Sense](https://www.kaggle.com/datasets/tekbahadurkshetri/landslide4sense)
dataset — 128x128 HDF5 patches with 14 channels (Sentinel-2 B1–B12, slope, DEM) — but
the channel recipe, band roles and file layout are all configuration, so other
HDF5-based multi-spectral datasets work without code changes.

---

## Quick start

```bash
pip install -r requirements.txt

# 1. Point the config at your data and inspect it
python main.py stats

# 2. Train
python main.py train

# 3. Evaluate the best checkpoint on the held-out test split
python main.py test --run-dir runs/landslide-unet/<timestamp>

# 4. Predict on new, unlabeled scenes
python main.py predict --run-dir runs/landslide-unet/<timestamp> \
    --input data/archive/ValidData/img --output predictions/
```

Expected data layout (configurable under `data:` in `configs/config.yaml`):

```
<data.root>/
├── TrainData/
│   ├── img/   image_1.h5 …   (key "img",  shape H×W×14)
│   └── mask/  mask_1.h5  …   (key "mask", shape H×W, values {0,1})
└── ValidData/
    └── img/   image_1.h5 …   (unlabeled)
```

---

## What was wrong with the original code

Every item below is fixed in this repository and pinned by a test in `tests/test_pipeline.py`.

### Correctness bugs

| # | Bug | Consequence | Fix |
|---|-----|-------------|-----|
| 1 | **Double sigmoid.** The model ended in `Conv2D(1, activation='sigmoid')` *and* `dice_loss` applied `tf.math.sigmoid(y_pred)` again. | Every prediction was squeezed into `[0.5, 0.73]`. Dice could never approach 1, and a 0.5 threshold was meaningless — the model was structurally unable to express confident background. **This alone caps achievable accuracy.** | Models emit raw logits; the activation is applied exactly once, inside the loss. `test_model_outputs_raw_logits` |
| 2 | **Metrics with the wrong signature.** `precision(true_positive, false_positive)` was registered as a Keras metric, so Keras called it as `precision(y_true, y_pred)` and computed `y_true / (y_true + y_pred)` elementwise. | The reported precision/recall/F1 were arbitrary numbers unrelated to the model. | Streaming confusion matrix; verified against an independent NumPy implementation. `test_metrics_match_independent_reference` |
| 3 | **Checkpoint monitored a metric that did not exist.** `ModelCheckpoint(monitor="val_f1_m")` in a notebook whose metric was named `f1_score`; the other notebook monitored `"f1_score"` — a training metric, also misnamed. | Checkpointing silently never fired on the intended criterion. | `train.monitor` is validated against the computed metrics and raises if absent. |
| 4 | **Per-batch metric averaging.** Keras averages a metric across batches; the mean of per-batch IoU is not the dataset IoU. | Reported IoU was biased, and batches with no landslide contributed `0/0`. | Counts accumulate over the whole split; ratios computed once at the end. `test_metrics_accumulate_over_batches_not_average` |
| 5 | **NDVI infinities.** `np.divide(nir - red, nir + red)` yields `inf` where `nir + red == 0`; the cleanup only checked `np.isnan`, and ran *before* NDVI was computed. | Infinities propagated into the network. | Guarded denominators; `nan_to_num` handles NaN **and** ±inf, after every derived index. `test_ndvi_is_finite_on_dead_pixels` |
| 6 | **Dice loss over the whole batch.** Numerator and denominator were summed across all 16 samples. | One large, easy landslide masks fifteen missed small ones — measured at loss 0.05 (global) vs 0.42 (per-image) for the same predictions. | Per-sample Dice, then mean (`loss.per_image_dice`). `test_per_image_dice_differs_from_global` |
| 7 | **No smoothing term.** `1 - 2*0/0` on an all-background batch. | `NaN` loss, which poisons every subsequent gradient. | `dice_smooth`; a correct empty prediction scores 0. `test_dice_loss_is_finite_on_empty_masks` |
| 8 | **Fragile image/mask pairing.** Two independent `sorted(glob(...))` calls; `image_10.h5` sorts before `image_2.h5`. | Worked only because both sides were misordered identically — one renamed file trains on shuffled labels, silently. | Pairing on the numeric id parsed from the filename; unmatched files raise. `test_pairing_survives_lexicographic_filenames` |
| 9 | **Unseeded split.** `train_test_split(..., shuffle=True)` with no `random_state`, and no torch/numpy seeding. | No two runs comparable; the validation set changed every run. | `seed_everything`, seeded generators and workers, split ids written to `splits.json`. |
| 10 | **Dead code / wrong scaling.** `s = Lambda(lambda x: x / 255)(inputs)` was computed and never used — and dividing surface reflectance by 255 would be wrong anyway. | Misleading; the intended normalization never happened. | Removed; normalization is explicit and fitted from data. |

### Methodology problems

| # | Problem | Why it matters | Fix |
|---|---------|----------------|-----|
| 11 | **Per-patch max normalization** (`1 - band / (band.max() / 2)`). | A pixel's value depended on the brightest pixel beside it — not reproducible at inference, not comparable across patches, and it inverted the image. It also destroyed absolute elevation, one of the most informative terrain signals. | Channel statistics fitted **once on the train split**, cached to `stats.json`, stored in the checkpoint. `test_normalizer_is_not_per_sample` |
| 12 | **Statistics leaked across the split.** Normalization was applied before splitting. | Validation scores optimistically biased. | Statistics fitted on train indices only. |
| 13 | **No augmentation at all.** | A 2 M-parameter U-Net on 3,799 patches overfits within a few epochs. | Geometry-safe augmentation (flips, rot90, transpose, shift/scale/rotate); photometric ops kept restrained because sRGB colour jitter is meaningless on reflectance and elevation. `test_augmentation_keeps_mask_aligned` |
| 14 | **No class-imbalance handling** beyond plain Dice. | Landslides are ~2% of pixels; 98% pixel accuracy is achieved by predicting nothing. | `pos_weight: auto` (measured neg/pos, capped), BCE+Dice, Focal, Tversky, Focal Tversky. `test_pos_weight_auto_is_capped`, `test_tversky_beta_favours_recall` |
| 15 | **Fixed 0.5 threshold, never tuned.** | With `pos_weight` the probability distribution shifts; the F1-optimal cut is rarely 0.5. In the smoke run above: **F1 0.39 at 0.5 vs 0.67 at 0.65.** | Threshold swept on validation in the same pass and stored in the checkpoint. `test_threshold_tuning_finds_the_better_operating_point` |
| 16 | **`EarlyStopping(patience=2)`, no `restore_best_weights`.** | Stops on the first noisy plateau, and the saved model is rarely the best one. | Configurable patience with `min_delta`; the best checkpoint is written whenever the monitor improves. |
| 17 | **`plt.imshow` on inverted, unbounded values.** | matplotlib silently clipped — the "RGB image" panel was a colour negative. | Percentile-stretched composites from the raw bands. |

### Performance bottlenecks

| # | Bottleneck | Cost | Fix |
|---|-----------|------|-----|
| 18 | **Whole dataset in RAM as float64**: `np.zeros((3799, 128, 128, 6))`. | 2.2 GB, doubled to ~4.5 GB by the `train_test_split` copy — before a single batch. Also caps the dataset at what fits in memory. | Lazy per-item HDF5 reads in DataLoader workers; float32 throughout. Optional `cache_in_memory` for small datasets. |
| 19 | **Single-threaded preprocessing** in a Python loop before training. | Minutes of dead time on every run; the GPU idles. | Multi-worker DataLoader with prefetch, pinned memory and persistent workers. |
| 20 | **No mixed precision.** | ~2x slower and ~2x the memory on any modern GPU. | AMP with automatic bf16 (no GradScaler needed) or fp16 + GradScaler. |
| 21 | **No normalization layers** in the U-Net. | Untrainable above ~1e-4 when input channels span 0.3 to 600 (reflectance vs metres of elevation). | BatchNorm/GroupNorm in every block. |
| 22 | **`epochs=200` with no LR schedule.** | Wasted compute; no convergence refinement. | Cosine/OneCycle/plateau/step schedules with warmup. |

---

## Architecture

```text
landslide_segmentation/
├── configs/config.yaml       # every hyperparameter, path, seed — nothing hard-coded
├── data/
│   ├── dataset.py            # HDF5 reader, channel recipe, normalization, pairing
│   ├── transforms.py         # albumentations + numpy fallback augmentation
│   └── datamodule.py         # splits, statistics, DataLoaders
├── models/
│   ├── architectures.py      # UNet, ResNet-encoder UNet, smp passthrough
│   └── loss.py               # BCE/Dice/Focal/Tversky/FocalTversky, combos
├── engine/
│   ├── trainer.py            # AMP, accumulation, scheduling, checkpoints, early stopping
│   ├── evaluator.py          # IoU/mIoU, F1/Dice, precision, recall, threshold tuning, TTA
│   └── predict.py            # patch + full-scene sliding-window inference
├── utils/
│   ├── config.py             # YAML + dotted CLI overrides
│   ├── common.py             # seeding, device, logging, checkpoint IO
│   ├── metrics.py            # streaming confusion matrix
│   └── visualizer.py         # composites, overlays, error maps, curves
├── tests/test_pipeline.py    # one regression test per bug above
├── main.py                   # CLI: train | test | predict | stats
└── requirements.txt
```

### Key design decisions

**The channel recipe is the single source of truth.** `data.channels` is an ordered
list of raw bands and derived spectral indices:

```yaml
channels:
  - band: 3        # Red (B4)
  - band: 2        # Green (B3)
  - band: 1        # Blue (B2)
  - index: ndvi    # vegetation loss is the primary landslide signal
  - band: 12       # slope
  - band: 13       # elevation
```

`model.in_channels` is derived from its length, so adding a band never requires
touching the model config. Available indices: `ndvi`, `ndwi`, `ndmi`, `savi`, `bsi`
(bare soil index — high over fresh landslide scars). To train on all 14 raw bands
plus two indices, just list them.

**Checkpoints are self-contained.** Each `.pt` carries the model weights, the resolved
config, the normalization statistics and the validation-tuned threshold. `predict`
needs nothing but the checkpoint file — the run directory can be deleted, and the
config file can change, without invalidating a trained model.

**Every run is reproducible from its directory:**

```
runs/landslide-unet/20260826-224106/
├── config.yaml          # fully resolved, including CLI overrides
├── environment.json     # torch/CUDA/GPU/python versions, exact command line
├── splits.json          # sample ids per split — regenerated identically on reuse
├── stats.json           # normalization statistics (train split only)
├── metrics.csv          # per-epoch metrics
├── checkpoints/{best,last}.pt
└── figures/             # training curves, threshold sweep, prediction overlays
```

---

## Usage

### Configuration overrides

Any key can be overridden from the command line with dotted paths — no config editing
for experiments:

```bash
python main.py train --opts train.lr=1e-4 loss.name=focal_tversky model.unet.base_width=64
python main.py train --opts model.arch=unet_resnet model.unet_resnet.encoder=resnet34
python main.py train --opts data.split.strategy=stratified_positive train.epochs=150
```

### Handling class imbalance

Landslide pixels are roughly 2% of the dataset. `python main.py stats` reports the
exact ratio and the `pos_weight` it implies. Options, roughly in order of what to try:

| `loss.name` | When to use |
|-------------|-------------|
| `bce_dice` *(default)* | Best general starting point. BCE gives a well-conditioned pixel-wise gradient everywhere; Dice optimises the overlap statistic you actually report. |
| `focal_tversky` | When recall matters more than precision — a missed landslide costs more than a false alarm. Set `tversky.beta > tversky.alpha`. |
| `focal` | Very extreme imbalance (<0.5% foreground), where even weighted BCE is dominated by easy background. |
| `dice` | Rarely alone — the gradient is unstable when predictions are near-empty. |

`loss.pos_weight: auto` measures `neg/pos` on the train split and clamps it to
`pos_weight_cap` (default 20). The cap matters: an uncapped weight of several hundred
destabilises fp16 gradients.

### Full-scene inference

Training patches are 128x128, but real scenes are not. `predict.sliding_window` tiles
an arbitrarily large raster with overlap and blends the tiles with a raised-cosine
window, which removes the grid seams that plain averaging leaves where a landslide
straddles a tile boundary:

```bash
python main.py predict --checkpoint runs/.../checkpoints/best.pt \
    --input scene.h5 --output predictions/ \
    --opts predict.sliding_window.enabled=true predict.sliding_window.overlap=0.25 \
           predict.save_format=geotiff eval.tta=true
```

Output formats: `png`, `npy`, `h5`, `geotiff` (needs `rasterio`).

### Multi-class segmentation

Set `data.num_classes: N` and `loss.name: ce_dice`. Masks are read as integer class
maps, the model emits `N` logits, and metrics report per-class IoU alongside mIoU.
`data.ignore_index` excludes unlabeled pixels from both loss and metrics.

### Resuming

```bash
python main.py train --run-dir runs/.../ --opts train.resume=auto
```

Restores model, optimizer, scheduler, AMP scaler and EMA state, and continues at the
next epoch. Splits and statistics are read back from the run directory, so the
resumed run trains on exactly the same partition.

---

## Metrics

Reported for the **positive (landslide) class**, accumulated over the whole split:

- **IoU** — the headline number for segmentation benchmarks.
- **Dice / F1** — identical for a binary set; the default `train.monitor`.
- **Precision / Recall** — the operational trade-off; tune via `loss.tversky.beta` and the threshold.
- **mIoU** — mean over classes, matching the Landslide4Sense convention.
- **Pixel accuracy** — reported for completeness. **Ignore it.** Predicting all
  background scores ~98% on this dataset.

---

## Testing

```bash
python -m pytest tests/ -v
```

21 tests, no GPU or dataset download required — they build a small synthetic HDF5
dataset in a temp directory. Each maps to a numbered bug in the table above.

---

## Notes on the dataset

Landslide4Sense band indices (0-based) as used in `data.band_roles`:

| Index | Band | Index | Band |
|-------|------|-------|------|
| 0 | B1 coastal aerosol | 7 | **B8 NIR** |
| 1 | **B2 blue** | 8 | B8A narrow NIR |
| 2 | **B3 green** | 9 | B9 water vapour |
| 3 | **B4 red** | 10 | **B11 SWIR-1** |
| 4 | B5 red edge 1 | 11 | **B12 SWIR-2** |
| 5 | B6 red edge 2 | 12 | **slope** |
| 6 | B7 red edge 3 | 13 | **elevation (DEM)** |

Slope and elevation are the strongest non-spectral predictors — landslides occur on
steep terrain — which is why the default recipe keeps them and why per-patch
normalization (which destroyed absolute elevation) was worth removing.
