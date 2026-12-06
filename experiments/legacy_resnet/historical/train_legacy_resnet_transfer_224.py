#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fine-tune legacy ResNet34 FPN/DeepLabV3+ checkpoints on Size_224_filtered.

Place this file beside ``evaluate_legacy_resnet_transfer.py`` in
``./historical_workstation/ML``.  The evaluation module is reused deliberately so model
construction, legacy checkpoint decoding, test metrics, and visualizations are
identical to the preceding zero-shot experiment.

Protocol:
  * initialize strictly from FPN_resnet34_best.pth and
    DeepLabV3Plus_resnet34_best.pth;
  * train only on Size_224_filtered/train, select on val Dice at threshold 0.5;
  * no balancing or reduced samples; native 224 input/output;
  * CE/BCE 0.4 + soft Dice 0.6, foreground weight 5;
  * max 600 epochs, 10-epoch warm-up, patience 15;
  * evaluate the test split exactly once after loading the best checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
EVALUATOR_CANDIDATES = (
    SCRIPT_DIR / "evaluate_legacy_resnet_transfer.py",
    SCRIPT_DIR / "evaluate_legacy_resnet_transfer_ML_FINAL_V3.py",
)


def load_evaluator_module():
    evaluator_path = next((p for p in EVALUATOR_CANDIDATES if p.is_file()), None)
    if evaluator_path is None:
        checked = "\n  - ".join(str(p) for p in EVALUATOR_CANDIDATES)
        raise FileNotFoundError(
            "The zero-shot evaluator is required beside this training script. "
            f"Checked:\n  - {checked}"
        )
    spec = importlib.util.spec_from_file_location("legacy_transfer_eval", evaluator_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import evaluator: {evaluator_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, evaluator_path


base, EVALUATOR_PATH = load_evaluator_module()

DEFAULT_DATA_ROOT = Path(
    "./historical_workstation/Myidea/Consolidation_Multiscale_Patches/Size_224_filtered"
)
DEFAULT_WEIGHTS_ROOT = Path("./historical_workstation/ML/ablation_weights")
DEFAULT_OUTPUT_ROOT = Path("./historical_workstation/ML/Evaluation/finetune_224")
EXPECTED_COUNTS = {"train": 27008, "val": 2813, "test": 3660}
MODEL_SPECS = {
    "fpn_resnet34": ("FPN", "FPN_resnet34_best.pth"),
    "deeplabv3plus_resnet34": (
        "DeepLabV3Plus",
        "DeepLabV3Plus_resnet34_best.pth",
    ),
}


class FineTuneDataset(base.BenchmarkDataset):
    """Evaluator-identical loading plus train-only horizontal flipping."""

    def __init__(self, *args, augment: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.augment = bool(augment)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = super().__getitem__(index)
        if self.augment and torch.rand(()) < 0.5:
            item["image"] = torch.flip(item["image"], dims=(-1,))
            item["mask"] = torch.flip(item["mask"], dims=(-1,))
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--models", nargs="+", choices=tuple(MODEL_SPECS), default=list(MODEL_SPECS)
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=0.4)
    parser.add_argument("--dice-weight", type=float, default=0.6)
    parser.add_argument("--foreground-weight", type=float, default=5.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--normalization",
        choices=("imagenet", "dataset", "none"),
        default="imagenet",
        help="Default matches the preceding zero-shot command and legacy SMP weights.",
    )
    parser.add_argument("--dataset-mean", type=float, default=0.100638)
    parser.add_argument("--dataset-std", type=float, default=0.145868)
    parser.add_argument(
        "--output-mode",
        choices=("auto", "sigmoid", "softmax_argmax", "softmax_threshold"),
        default="auto",
    )
    parser.add_argument("--consolidation-channel", type=int, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--visual-cases", type=int, default=5)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume each selected model from its output directory last.pth.",
    )
    parser.add_argument("--skip-count-check", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(
    dataset: FineTuneDataset,
    batch_size: int,
    workers: int,
    shuffle: bool,
    device: torch.device,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
    )


def check_split_counts(
    datasets: Mapping[str, FineTuneDataset], skip: bool
) -> None:
    for split, dataset in datasets.items():
        print(f"[DATA] Size_224_filtered/{split}: {len(dataset)} pairs")
        expected = EXPECTED_COUNTS[split]
        if not skip and len(dataset) != expected:
            raise RuntimeError(
                f"Expected {expected} pairs in {split}, found {len(dataset)}. "
                "Use the correct Size_224_filtered root. Pass --skip-count-check "
                "only if this count difference is intentional."
            )


def resize_logits(logits: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
    if tuple(logits.shape[-2:]) != tuple(images.shape[-2:]):
        logits = F.interpolate(
            logits, size=images.shape[-2:], mode="bilinear", align_corners=False
        )
    return logits


def soft_dice_loss(probability: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = probability.float()
    target = target.float()
    dims = tuple(range(1, probability.ndim))
    intersection = (probability * target).sum(dim=dims)
    denominator = probability.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
    return 1.0 - dice.mean()


def transfer_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    output_channels: int,
    consolidation_channel: int,
    ce_weight: float,
    dice_weight: float,
    foreground_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Adapt binary consolidation supervision without replacing the old head."""
    logits_fp32 = logits.float()
    target_float = target.float()
    if output_channels >= 3:
        if consolidation_channel == 0:
            raise ValueError(
                "For a multiclass legacy head, channel 0 is reserved for background."
            )
        class_target = torch.where(
            target.bool(),
            torch.full_like(target, consolidation_channel, dtype=torch.long),
            torch.zeros_like(target, dtype=torch.long),
        )
        class_weights = torch.ones(
            output_channels, device=logits.device, dtype=torch.float32
        )
        class_weights[consolidation_channel] = foreground_weight
        region_loss = F.cross_entropy(
            logits_fp32, class_target, weight=class_weights
        )
        probability = torch.softmax(logits_fp32, dim=1)[:, consolidation_channel]
        region_name = "cross_entropy"
    else:
        positive_logits = logits_fp32[:, consolidation_channel]
        pos_weight = torch.as_tensor(
            foreground_weight, device=logits.device, dtype=torch.float32
        )
        region_loss = F.binary_cross_entropy_with_logits(
            positive_logits, target_float, pos_weight=pos_weight
        )
        probability = torch.sigmoid(positive_logits)
        region_name = "binary_cross_entropy"

    dice_loss = soft_dice_loss(probability, target_float)
    total = ce_weight * region_loss + dice_weight * dice_loss
    return total, {
        region_name: float(region_loss.detach()),
        "dice_loss": float(dice_loss.detach()),
        "total_loss": float(total.detach()),
    }


def epoch_lr(
    epoch_index: int,
    epochs: int,
    warmup_epochs: int,
    base_lr: float,
    min_lr: float,
) -> float:
    if warmup_epochs > 0 and epoch_index < warmup_epochs:
        return base_lr * float(epoch_index + 1) / float(warmup_epochs)
    remaining = max(epochs - warmup_epochs, 1)
    progress = min(max((epoch_index - warmup_epochs) / remaining, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def dice_per_case(
    prediction: torch.Tensor, target: torch.Tensor
) -> Tuple[float, int]:
    prediction = prediction.bool().flatten(1)
    target = target.bool().flatten(1)
    gt_nonempty = target.any(dim=1)
    if not gt_nonempty.any():
        return 0.0, 0
    prediction = prediction[gt_nonempty]
    target = target[gt_nonempty]
    tp = (prediction & target).sum(dim=1).float()
    fp = (prediction & ~target).sum(dim=1).float()
    fn = (~prediction & target).sum(dim=1).float()
    dice = 2.0 * tp / (2.0 * tp + fp + fn).clamp_min(1.0)
    return float(dice.sum()), int(dice.numel())


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    output_channels: int,
    consolidation_channel: int,
    args: argparse.Namespace,
    description: str,
) -> Dict[str, float]:
    model.train()
    loss_sum = 0.0
    sample_count = 0
    dice_sum = 0.0
    dice_count = 0
    progress = tqdm(loader, desc=description, dynamic_ncols=True)
    for batch in progress:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            logits = base.extract_logits(model(images))
            logits = resize_logits(logits, images)
        loss, components = transfer_loss(
            logits,
            masks,
            output_channels,
            consolidation_channel,
            args.ce_weight,
            args.dice_weight,
            args.foreground_weight,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss: {components}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        if not torch.isfinite(torch.as_tensor(grad_norm)):
            raise FloatingPointError(f"Non-finite gradient norm: {grad_norm}")
        optimizer.step()

        with torch.no_grad():
            _, prediction = base.decode_prediction(
                logits.float(),
                args.resolved_output_mode,
                consolidation_channel,
                args.threshold,
            )
            batch_dice_sum, batch_dice_count = dice_per_case(prediction, masks)
        current_batch = images.shape[0]
        loss_sum += float(loss.detach()) * current_batch
        sample_count += current_batch
        dice_sum += batch_dice_sum
        dice_count += batch_dice_count
        progress.set_postfix(
            loss=f"{loss_sum / max(sample_count, 1):.4f}",
            dice=f"{dice_sum / max(dice_count, 1):.4f}",
        )
    return {
        "train_loss": loss_sum / max(sample_count, 1),
        "train_dice": dice_sum / max(dice_count, 1),
        "train_metric_count": dice_count,
    }


@torch.inference_mode()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    output_channels: int,
    consolidation_channel: int,
    args: argparse.Namespace,
    description: str,
) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    dice_sum = 0.0
    dice_count = 0
    for batch in tqdm(loader, desc=description, dynamic_ncols=True):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            logits = base.extract_logits(model(images))
            logits = resize_logits(logits, images)
        loss, _ = transfer_loss(
            logits,
            masks,
            output_channels,
            consolidation_channel,
            args.ce_weight,
            args.dice_weight,
            args.foreground_weight,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss")
        _, prediction = base.decode_prediction(
            logits.float(),
            args.resolved_output_mode,
            consolidation_channel,
            args.threshold,
        )
        batch_dice_sum, batch_dice_count = dice_per_case(prediction, masks)
        current_batch = images.shape[0]
        loss_sum += float(loss) * current_batch
        sample_count += current_batch
        dice_sum += batch_dice_sum
        dice_count += batch_dice_count
    if dice_count == 0:
        raise RuntimeError("Validation has no GT-nonempty case; Dice is undefined")
    return {
        "val_loss": loss_sum / max(sample_count, 1),
        "val_dice": dice_sum / dice_count,
        "val_metric_count": dice_count,
    }


def save_history(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_dice: float,
    epochs_without_improvement: int,
    metadata: Mapping[str, Any],
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_dice": best_val_dice,
            "epochs_without_improvement": epochs_without_improvement,
            "metadata": dict(metadata),
        },
        path,
    )


def load_resume(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> Tuple[int, float, int]:
    checkpoint = base.torch_load_cpu(path)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = int(checkpoint["epoch"])
    best = float(checkpoint["best_val_dice"])
    stale = int(checkpoint["epochs_without_improvement"])
    print(
        f"[RESUME] {path}: completed_epoch={start_epoch}, "
        f"best_val_dice={best:.6f}, patience_counter={stale}"
    )
    return start_epoch, best, stale


def build_summary_record(
    model_name: str,
    architecture: str,
    checkpoint_path: Path,
    input_channels: int,
    output_channels: int,
    mode: str,
    channel: int,
    args: argparse.Namespace,
    summary: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "model": model_name,
        "architecture": architecture,
        "size": 224,
        "split": "test",
        "checkpoint": str(checkpoint_path),
        "input_channels": input_channels,
        "output_channels": output_channels,
        "decode_mode": mode,
        "consolidation_channel": channel,
        "normalization": args.normalization,
        "threshold": args.threshold,
        "Mean-dice": summary["dice_mean"],
        "Std-dice": summary["dice_std"],
        "Mean-iou": summary["iou_mean"],
        "Std-iou": summary["iou_std"],
        "Mean-Recall": summary["recall_mean"],
        "Std-Recall": summary["recall_std"],
        "Mean-Precision": summary["precision_mean"],
        "Std-Precision": summary["precision_std"],
        "empty_prediction_count": summary["empty_prediction_count"],
        "Mean-HD95": summary["hd95_mean"],
        "Std-HD95": summary["hd95_std"],
        "Mean-HD": summary["hd_mean"],
        "Std-HD": summary["hd_std"],
        "HD-valid-count": summary["hd_valid_count"],
        "Mean-Delta-CC": summary["cc_delta_mean"],
        "Std-Delta-CC": summary["cc_delta_std"],
        "Mean-Abs-Delta-CC": summary["abs_cc_delta_mean"],
        "Std-Abs-Delta-CC": summary["abs_cc_delta_std"],
        "Efficiency-ms-image": summary["inference_time_ms_mean"],
        "Efficiency-std": summary["inference_time_ms_std"],
        "N": summary["evaluated_gt_nonempty_count"],
    }


def evaluate_best(
    model: torch.nn.Module,
    model_name: str,
    architecture: str,
    run_dir: Path,
    best_path: Path,
    test_dataset: FineTuneDataset,
    test_loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    input_channels: int,
    output_channels: int,
    mode: str,
    channel: int,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    checkpoint = base.torch_load_cpu(best_path)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    rows = base.evaluate(
        model,
        test_loader,
        device,
        amp_enabled,
        amp_dtype,
        mode,
        channel,
        args.threshold,
        f"{model_name} Size_224 test",
    )
    summary = base.summarize(rows)
    base.write_cases(run_dir / "test_cases.csv", rows)
    base.write_json(run_dir / "test_summary.json", summary)

    ranked = sorted(
        (row for row in rows if int(row["metric_included"]) == 1),
        key=lambda row: float(row["dice"]),
    )
    index_by_name = {
        image_path.name: index
        for index, (image_path, _) in enumerate(test_dataset.pairs)
    }
    visual_n = min(args.visual_cases, len(ranked))
    if visual_n:
        base.save_ranked_visuals(
            run_dir / f"test_bottom{visual_n}_dice.png",
            f"{model_name} Size_224 test: Bottom-{visual_n}",
            ranked[:visual_n],
            model,
            test_dataset,
            index_by_name,
            device,
            amp_enabled,
            amp_dtype,
            mode,
            channel,
            args.threshold,
        )
        base.save_ranked_visuals(
            run_dir / f"test_top{visual_n}_dice.png",
            f"{model_name} Size_224 test: Top-{visual_n}",
            list(reversed(ranked[-visual_n:])),
            model,
            test_dataset,
            index_by_name,
            device,
            amp_enabled,
            amp_dtype,
            mode,
            channel,
            args.threshold,
        )
    return build_summary_record(
        model_name,
        architecture,
        best_path,
        input_channels,
        output_channels,
        mode,
        channel,
        args,
        summary,
    )


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
        raise ValueError("epochs, patience, and batch-size must be positive")
    if args.warmup_epochs < 0 or args.warmup_epochs > args.epochs:
        raise ValueError("warmup-epochs must be in [0, epochs]")
    if not 0.0 < args.threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if args.lr <= 0 or args.min_lr < 0 or args.min_lr > args.lr:
        raise ValueError("Require 0 <= min-lr <= lr and lr > 0")
    if args.ce_weight < 0 or args.dice_weight < 0:
        raise ValueError("Loss weights must be non-negative")
    if not math.isclose(args.ce_weight + args.dice_weight, 1.0, abs_tol=1e-8):
        raise ValueError("ce-weight + dice-weight must equal 1")
    if args.dataset_std <= 0:
        raise ValueError("dataset-std must be positive")

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    weights_root = args.weights_root.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    master_summary = output_root / "summary.csv"
    if master_summary.exists() and not args.resume:
        master_summary.unlink()

    print(
        f"evaluator={EVALUATOR_PATH}\n"
        f"torch={torch.__version__}, device={device}, amp={amp_enabled}, "
        f"amp_dtype={args.amp_dtype}\n"
        f"data_root={data_root}\noutput_root={output_root}"
    )

    for model_index, model_name in enumerate(args.models):
        architecture, checkpoint_filename = MODEL_SPECS[model_name]
        source_checkpoint = (weights_root / checkpoint_filename).resolve()
        if not source_checkpoint.is_file():
            raise FileNotFoundError(source_checkpoint)

        checkpoint = base.torch_load_cpu(source_checkpoint)
        raw_state, state_container, _ = base.extract_state_dict(checkpoint)
        state = base.strip_common_wrappers(raw_state)
        input_channels, output_channels, input_key, output_key = (
            base.infer_model_dimensions(state)
        )
        mode, channel = base.resolve_decode(
            output_channels, args.output_mode, args.consolidation_channel
        )
        args.resolved_output_mode = mode
        model, constructor_source = base.build_model(
            architecture, input_channels, output_channels
        )
        base.load_state_strict(model, state, source_checkpoint)
        model.to(device)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        trainable_count = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )

        datasets = {
            split: FineTuneDataset(
                data_root,
                split,
                input_channels,
                args.normalization,
                args.dataset_mean,
                args.dataset_std,
                augment=split == "train",
            )
            for split in ("train", "val", "test")
        }
        check_split_counts(datasets, args.skip_count_check)
        loaders = {
            split: make_loader(
                datasets[split],
                args.batch_size,
                args.workers,
                split == "train",
                device,
                args.seed + model_index * 100 + index,
            )
            for index, split in enumerate(("train", "val", "test"))
        }

        run_dir = output_root / model_name
        run_dir.mkdir(parents=True, exist_ok=True)
        best_path = run_dir / "best.pth"
        last_path = run_dir / "last.pth"
        history_path = run_dir / "training_history.csv"
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )

        start_epoch = 0
        best_val_dice = -float("inf")
        epochs_without_improvement = 0
        history: List[Dict[str, Any]] = []
        if args.resume:
            if not last_path.is_file():
                raise FileNotFoundError(
                    f"--resume requested but checkpoint does not exist: {last_path}"
                )
            start_epoch, best_val_dice, epochs_without_improvement = load_resume(
                last_path, model, optimizer
            )
            if history_path.is_file():
                with history_path.open("r", encoding="utf-8-sig", newline="") as handle:
                    history = list(csv.DictReader(handle))

        settings = {
            "model": model_name,
            "architecture": architecture,
            "encoder": "resnet34",
            "source_checkpoint": str(source_checkpoint),
            "source_state_container": state_container,
            "input_channels": input_channels,
            "output_channels": output_channels,
            "input_weight_key": input_key,
            "output_weight_key": output_key,
            "decode_mode": mode,
            "consolidation_channel": channel,
            "normalization": args.normalization,
            "dataset_mean": args.dataset_mean,
            "dataset_std": args.dataset_std,
            "data_root": str(data_root),
            "epochs_max": args.epochs,
            "patience": args.patience,
            "warmup_epochs": args.warmup_epochs,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "workers": args.workers,
            "threshold": args.threshold,
            "loss": {
                "region_weight": args.ce_weight,
                "dice_weight": args.dice_weight,
                "foreground_weight": args.foreground_weight,
                "multiclass": "weighted cross-entropy + consolidation soft Dice",
                "binary_or_multilabel": "consolidation-channel BCEWithLogits + soft Dice",
            },
            "augmentation": "train-only random horizontal flip p=0.5",
            "sampling": "full traversal, shuffle train only, no balancing",
            "selection": "highest val per-image macro Dice at fixed threshold 0.5",
            "test_usage": "once, after early stopping, using best checkpoint",
            "amp": amp_enabled,
            "amp_dtype": args.amp_dtype,
            "grad_clip": args.grad_clip,
            "seed": args.seed,
            "parameters_total": parameter_count,
            "parameters_trainable": trainable_count,
            "model_constructor": constructor_source,
            "evaluator_module": str(EVALUATOR_PATH),
            "expected_counts": EXPECTED_COUNTS,
        }
        base.write_json(run_dir / "training_settings.json", settings)

        print("\n" + "=" * 92)
        print(f"model={model_name}, constructor={constructor_source}")
        print(f"source_checkpoint={source_checkpoint}")
        print(f"input_channels={input_channels}, output_channels={output_channels}")
        print(f"decode_mode={mode}, consolidation_channel={channel}")
        print(
            f"parameters={parameter_count:,}, trainable={trainable_count:,}, "
            f"normalization={args.normalization}"
        )
        print("=" * 92)

        # Preflight before the first optimizer update.
        sample = next(iter(loaders["train"]))
        sample_images = sample["image"].to(device, non_blocking=True)
        sample_masks = sample["mask"].to(device, non_blocking=True)
        model.train()
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            sample_logits = resize_logits(
                base.extract_logits(model(sample_images)), sample_images
            )
        sample_loss, sample_components = transfer_loss(
            sample_logits,
            sample_masks,
            output_channels,
            channel,
            args.ce_weight,
            args.dice_weight,
            args.foreground_weight,
        )
        if (
            tuple(sample_logits.shape[-2:]) != (224, 224)
            or sample_logits.shape[1] != output_channels
            or not torch.isfinite(sample_logits).all()
            or not torch.isfinite(sample_loss)
        ):
            raise RuntimeError(
                f"Preflight failed: logits={tuple(sample_logits.shape)}, "
                f"finite={bool(torch.isfinite(sample_logits).all())}, "
                f"loss={sample_components}"
            )
        print(
            f"[PREFLIGHT OK] input={tuple(sample_images.shape)}, "
            f"output={tuple(sample_logits.shape)}, loss={float(sample_loss):.6f}"
        )
        del sample, sample_images, sample_masks, sample_logits, sample_loss

        metadata = {
            "model": model_name,
            "architecture": architecture,
            "encoder": "resnet34",
            "source_checkpoint": str(source_checkpoint),
            "input_channels": input_channels,
            "output_channels": output_channels,
            "decode_mode": mode,
            "consolidation_channel": channel,
            "normalization": args.normalization,
            "threshold": args.threshold,
        }

        for epoch_index in range(start_epoch, args.epochs):
            epoch_number = epoch_index + 1
            lr = epoch_lr(
                epoch_index,
                args.epochs,
                args.warmup_epochs,
                args.lr,
                args.min_lr,
            )
            set_optimizer_lr(optimizer, lr)
            start_time = time.perf_counter()
            train_stats = train_one_epoch(
                model,
                loaders["train"],
                optimizer,
                device,
                amp_enabled,
                amp_dtype,
                output_channels,
                channel,
                args,
                f"{model_name} epoch {epoch_number:03d}/{args.epochs} train",
            )
            val_stats = validate(
                model,
                loaders["val"],
                device,
                amp_enabled,
                amp_dtype,
                output_channels,
                channel,
                args,
                f"{model_name} epoch {epoch_number:03d}/{args.epochs} val",
            )
            improved = val_stats["val_dice"] > best_val_dice + 1e-8
            if improved:
                best_val_dice = val_stats["val_dice"]
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            row = {
                "epoch": epoch_number,
                "lr": lr,
                **train_stats,
                **val_stats,
                "best_val_dice": best_val_dice,
                "improved": int(improved),
                "patience_counter": epochs_without_improvement,
                "epoch_seconds": time.perf_counter() - start_time,
            }
            history.append(row)
            save_history(history_path, history)
            save_checkpoint(
                last_path,
                model,
                optimizer,
                epoch_number,
                best_val_dice,
                epochs_without_improvement,
                metadata,
            )
            if improved:
                save_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    epoch_number,
                    best_val_dice,
                    epochs_without_improvement,
                    metadata,
                )
            print(
                f"[EPOCH {epoch_number:03d}] lr={lr:.3e} "
                f"train_loss={train_stats['train_loss']:.6f} "
                f"train_dice={train_stats['train_dice']:.6f} "
                f"val_loss={val_stats['val_loss']:.6f} "
                f"val_dice={val_stats['val_dice']:.6f} "
                f"best={best_val_dice:.6f} "
                f"patience={epochs_without_improvement}/{args.patience}"
            )
            if epochs_without_improvement >= args.patience:
                print(f"[EARLY STOP] best_val_dice={best_val_dice:.6f}")
                break

        if not best_path.is_file():
            raise RuntimeError(f"Best checkpoint was not created: {best_path}")

        record = evaluate_best(
            model,
            model_name,
            architecture,
            run_dir,
            best_path,
            datasets["test"],
            loaders["test"],
            device,
            amp_enabled,
            amp_dtype,
            input_channels,
            output_channels,
            mode,
            channel,
            args,
        )
        base.append_master_summary(master_summary, record)
        print(json.dumps(record, ensure_ascii=False, indent=2))

        del model, optimizer, checkpoint, raw_state, state, datasets, loaders
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[DONE] fine-tuning summary: {master_summary}")


if __name__ == "__main__":
    main()