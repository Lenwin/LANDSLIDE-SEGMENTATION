#!/usr/bin/env python3
"""Single entry point for the landslide segmentation pipeline.

    python main.py train                         # train with configs/config.yaml
    python main.py train --opts train.epochs=50 loss.name=focal_tversky
    python main.py test  --run-dir runs/.../      # evaluate the best checkpoint
    python main.py predict --checkpoint best.pt --input /data/ValidData/img
    python main.py stats                          # inspect the dataset, fit statistics

Every run writes a self-contained directory holding the resolved config, the split
ids, the normalisation statistics, checkpoints, metrics.csv and figures — so any
result can be reproduced from the directory alone.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.datamodule import LandslideDataModule
from engine.evaluator import evaluate, format_report, save_report
from engine.predict import load_model_from_checkpoint, predict
from engine.trainer import Trainer
from models.architectures import build_model
from models.loss import build_loss, resolve_pos_weight
from utils.common import (
    get_logger,
    resolve_device,
    seed_everything,
    setup_logger,
)
from utils.config import Config, load_config
from utils.visualizer import plot_history, plot_samples, plot_threshold_sweep

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "config.yaml"


# --------------------------------------------------------------------------- #
# Run directory
# --------------------------------------------------------------------------- #
def make_run_dir(cfg: Config, explicit: str | None = None) -> Path:
    if explicit:
        run_dir = Path(explicit)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg.project.output_dir) / str(cfg.project.name) / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_environment(run_dir: Path, cfg: Config) -> None:
    """Record the exact software/hardware context alongside the config."""
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": np.__version__,
        "command": " ".join(sys.argv),
        "seed": cfg.project.seed,
    }
    with (run_dir / "environment.json").open("w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2)
    cfg.dump(run_dir / "config.yaml")


def rgb_indices_from_config(cfg: Config) -> list[int]:
    """Positions of the R/G/B bands inside the assembled channel stack, for plotting."""
    roles = cfg.data.band_roles
    wanted = [int(roles.get("red", 3)), int(roles.get("green", 2)), int(roles.get("blue", 1))]
    positions = []
    for band in wanted:
        for i, entry in enumerate(cfg.data.channels):
            if entry.get("band") == band:
                positions.append(i)
                break
    return positions if len(positions) == 3 else [0, 1, 2]


def extra_channels_from_config(cfg: Config) -> dict[str, int]:
    """Named non-RGB channels worth showing in a figure (NDVI, slope, elevation)."""
    roles = cfg.data.band_roles
    slope_band = int(roles.get("slope", 12))
    elevation_band = int(roles.get("elevation", 13))
    out: dict[str, int] = {}
    for i, entry in enumerate(cfg.data.channels):
        if "index" in entry:
            out[str(entry["index"]).upper()] = i
        elif entry.get("band") == slope_band:
            out.setdefault("Slope", i)
        elif entry.get("band") == elevation_band:
            out.setdefault("Elevation", i)
    return out


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_train(cfg: Config, args: argparse.Namespace) -> int:
    run_dir = make_run_dir(cfg, args.run_dir)
    logger = setup_logger(run_dir)
    logger.info("Run directory: %s", run_dir)

    seed_everything(int(cfg.project.seed), bool(cfg.project.deterministic))
    device = resolve_device(str(cfg.project.device))

    datamodule = LandslideDataModule(cfg, run_dir)
    datamodule.setup("fit")

    # in/out channels are derived from the data config so they cannot drift.
    cfg.model.in_channels = datamodule.in_channels
    cfg.model.out_channels = int(cfg.data.num_classes)
    write_environment(run_dir, cfg)

    pos_weight = resolve_pos_weight(cfg, datamodule.positive_ratio())
    if pos_weight is not None:
        logger.info("Class imbalance: using pos_weight=%.2f", pos_weight)
    criterion = build_loss(cfg, pos_weight=pos_weight)
    model = build_model(cfg, datamodule.in_channels, int(cfg.data.num_classes))

    trainer = Trainer(
        cfg=cfg,
        model=model,
        criterion=criterion,
        train_loader=datamodule.train_dataloader(),
        val_loader=datamodule.val_dataloader(),
        device=device,
        run_dir=run_dir,
        normalizer_state=datamodule.normalizer.state_dict() if datamodule.normalizer else None,
    )
    result = trainer.fit()

    plot_history(result["history"], run_dir / "figures" / "training_curves.png")
    with (run_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(result["history"], handle, indent=2, default=float)

    # Evaluate the best checkpoint on the held-out test split, if there is one.
    test_loader = datamodule.test_dataloader()
    if test_loader is not None:
        logger.info("Evaluating the best checkpoint on the held-out test split")
        best_model, _, state = load_model_from_checkpoint(
            run_dir / "checkpoints" / "best.pt", device
        )
        results = evaluate(
            best_model, test_loader, device, cfg,
            criterion=criterion,
            threshold=state.get("best_threshold", cfg.eval.threshold),
            tune_threshold=bool(cfg.eval.tune_threshold),
            prefix="test/",
            use_tta=bool(cfg.eval.tta),
            collect_samples=int(cfg.eval.num_visualize),
        )
        print(format_report(results, "test/"))
        save_report(results, run_dir / "test_report.json")
        _write_figures(cfg, results, run_dir, "test")

    logger.info("Done. Artifacts in %s", run_dir)
    return 0


def cmd_test(cfg: Config, args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir) if args.run_dir else None
    logger = setup_logger(run_dir)
    seed_everything(int(cfg.project.seed), bool(cfg.project.deterministic))
    device = resolve_device(str(cfg.project.device))

    checkpoint = Path(args.checkpoint) if args.checkpoint else (run_dir / "checkpoints" / "best.pt")
    if not checkpoint.exists():
        logger.error("Checkpoint not found: %s", checkpoint)
        return 1

    model, ckpt_cfg, state = load_model_from_checkpoint(checkpoint, device)
    # Reuse the checkpoint's data config so splits and channels match training,
    # while honouring any eval-time overrides given on the command line.
    eval_cfg = ckpt_cfg.copy()
    eval_cfg["eval"] = cfg.eval
    eval_cfg["loader"] = cfg.loader
    eval_cfg["train"]["amp"] = cfg.train.amp

    datamodule = LandslideDataModule(eval_cfg, run_dir)
    datamodule.setup("test")
    if state.get("normalizer"):
        datamodule.load_statistics(state["normalizer"])

    split = args.split
    loader = {"test": datamodule.test_dataloader, "val": datamodule.val_dataloader,
              "train": datamodule.train_dataloader}[split]()
    if loader is None:
        logger.error("Split %r is empty; nothing to evaluate", split)
        return 1

    pos_weight = resolve_pos_weight(eval_cfg, datamodule.positive_ratio())
    criterion = build_loss(eval_cfg, pos_weight=pos_weight)
    threshold = args.threshold if args.threshold is not None else state.get("best_threshold")

    results = evaluate(
        model, loader, device, eval_cfg,
        criterion=criterion,
        threshold=threshold,
        tune_threshold=bool(cfg.eval.tune_threshold),
        prefix=f"{split}/",
        use_tta=bool(cfg.eval.tta),
        collect_samples=int(cfg.eval.num_visualize),
    )
    print(format_report(results, f"{split}/"))

    out_dir = run_dir or checkpoint.parent.parent
    save_report(results, out_dir / f"{split}_report.json")
    _write_figures(eval_cfg, results, out_dir, split)
    return 0


def cmd_predict(cfg: Config, args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir) if args.run_dir else None
    logger = setup_logger(run_dir)
    device = resolve_device(str(cfg.project.device))

    checkpoint = args.checkpoint or cfg.predict.get("checkpoint")
    if not checkpoint and run_dir:
        checkpoint = run_dir / "checkpoints" / "best.pt"
    if not checkpoint or not Path(checkpoint).exists():
        logger.error("Provide --checkpoint (or --run-dir containing checkpoints/best.pt)")
        return 1

    output_dir = Path(args.output or cfg.predict.output_dir)
    if run_dir and not Path(output_dir).is_absolute():
        output_dir = run_dir / output_dir

    summary = predict(
        cfg=cfg,
        checkpoint=checkpoint,
        source=args.input or cfg.predict.get("input"),
        output_dir=output_dir,
        device=device,
    )
    with (output_dir / "predictions.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=float)
    print(f"\nWrote {summary['count']} prediction(s) to {output_dir} "
          f"(threshold {summary['threshold']:.3f})")
    if "metrics" in summary:
        print("Mean per-image metrics: " +
              "  ".join(f"{k}={v:.4f}" for k, v in summary["metrics"].items()))
    return 0


def cmd_stats(cfg: Config, args: argparse.Namespace) -> int:
    """Dataset inspection: pairing, channel statistics, class balance, sample figures."""
    run_dir = make_run_dir(cfg, args.run_dir or "runs/_stats")
    logger = setup_logger(run_dir)
    seed_everything(int(cfg.project.seed), bool(cfg.project.deterministic))

    datamodule = LandslideDataModule(cfg, run_dir)
    datamodule.setup("fit")
    ratio = datamodule.positive_ratio()

    dataset = datamodule.base_dataset
    assert dataset is not None
    image, mask = dataset.read_raw(datamodule.splits["train"][0])

    print("\n" + "=" * 66)
    print(f"Samples            : {len(datamodule.pairs)}")
    print(f"Patch shape        : {image.shape[1:]}  ({image.shape[0]} channels)")
    print(f"Channel recipe     : {datamodule.channel_builder.names}")
    print(f"Splits             : train={len(datamodule.splits['train'])} "
          f"val={len(datamodule.splits['val'])} test={len(datamodule.splits.get('test', []))}")
    print(f"Foreground pixels  : {100 * ratio:.3f}%  "
          f"(neg/pos = {((1 - ratio) / max(ratio, 1e-9)):.1f}:1)")
    print(f"suggested pos_weight: {resolve_pos_weight(cfg, ratio)}")
    if datamodule.normalizer and datamodule.normalizer.mean is not None:
        mean = datamodule.normalizer.mean.reshape(-1)
        std = datamodule.normalizer.std.reshape(-1)  # type: ignore[union-attr]
        print("-" * 66)
        print(f"{'channel':<12}{'mean':>14}{'std':>14}")
        for name, m, s in zip(datamodule.channel_builder.names, mean, std):
            print(f"{name:<12}{m:>14.4f}{s:>14.4f}")
    print("=" * 66 + "\n")

    figures = run_dir / "figures" / "samples"
    samples = []
    for index in datamodule.splits["train"][: int(args.num_samples)]:
        raw_image, raw_mask = dataset.read_raw(index)
        samples.append({
            "id": dataset.pairs[index].sample_id,
            "image": raw_image,
            "target": raw_mask,
            "prob": None,
        })
    plot_samples(samples, figures, rgb_indices=rgb_indices_from_config(cfg),
                 extra_channels=extra_channels_from_config(cfg),
                 max_samples=int(args.num_samples))
    logger.info("Sample figures written to %s", figures)
    return 0


def _write_figures(cfg: Config, results: dict, out_dir: Path, split: str) -> None:
    if results.get("samples"):
        plot_samples(
            results["samples"],
            out_dir / "figures" / f"{split}_predictions",
            threshold=float(results.get(f"{split}/threshold", cfg.eval.threshold)),
            rgb_indices=rgb_indices_from_config(cfg),
            extra_channels=extra_channels_from_config(cfg),
            max_samples=int(cfg.eval.num_visualize),
        )
    if results.get("threshold_sweep"):
        plot_threshold_sweep(results["threshold_sweep"],
                             out_dir / "figures" / f"{split}_threshold_sweep.png")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _common_parser() -> argparse.ArgumentParser:
    """Flags shared by every subcommand.

    Defaults are suppressed so the parent and the subparser can both accept them —
    ``main.py --opts a=1 train`` and ``main.py train --opts a=1`` behave identically,
    and an unspecified flag on one side never clobbers the other.
    """
    common = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument("-c", "--config", help="Path to config.yaml")
    common.add_argument("--opts", nargs="*", metavar="KEY=VALUE",
                        help="Dotted config overrides, e.g. train.lr=1e-4 model.arch=unet_resnet")
    common.add_argument("--run-dir",
                        help="Run directory to write into (train) or read from (test/predict)")
    return common


def build_parser() -> argparse.ArgumentParser:
    common = _common_parser()
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Landslide semantic segmentation - train, test, predict.",
        parents=[common],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="Train a model", parents=[common])

    test_parser = sub.add_parser("test", help="Evaluate a checkpoint", parents=[common])
    test_parser.add_argument("--checkpoint", default=None)
    test_parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    test_parser.add_argument("--threshold", type=float, default=None,
                             help="Override the decision threshold stored in the checkpoint")

    predict_parser = sub.add_parser("predict", help="Run inference on new inputs", parents=[common])
    predict_parser.add_argument("--checkpoint", default=None)
    predict_parser.add_argument("--input", default=None, help="File, directory or glob")
    predict_parser.add_argument("--output", default=None, help="Output directory")

    stats_parser = sub.add_parser("stats", help="Inspect the dataset and fit statistics",
                                  parents=[common])
    stats_parser.add_argument("--num-samples", type=int, default=8)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Suppressed defaults mean these are absent unless the user passed them.
    config_path = getattr(args, "config", None) or str(DEFAULT_CONFIG)
    args.run_dir = getattr(args, "run_dir", None)
    cfg = load_config(config_path, getattr(args, "opts", []) or [])

    handlers = {"train": cmd_train, "test": cmd_test, "predict": cmd_predict, "stats": cmd_stats}
    try:
        return handlers[args.command](cfg, args)
    except KeyboardInterrupt:
        get_logger().warning("Interrupted by user")
        return 130
    except (FileNotFoundError, KeyError, ValueError) as exc:
        # Configuration and dataset problems are the common case; report them as one
        # readable line and keep the traceback behind LANDSLIDE_DEBUG=1.
        if os.environ.get("LANDSLIDE_DEBUG"):
            raise
        get_logger().error("%s: %s", type(exc).__name__, exc)
        print(f"\nerror: {exc}\n(set LANDSLIDE_DEBUG=1 for the full traceback)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
