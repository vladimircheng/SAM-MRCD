from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from UNetFormer_MMSAM import UNetFormer
from .checkpointing import load_checkpoint, save_checkpoint
from .data import build_loaders
from .evaluator import CLASS_NAMES, evaluate_full_tiles


HISTORY_FIELDS = (
    "epoch",
    "learning_rate",
    "train_loss",
    "train_ce_loss",
    "train_dice_loss",
    "oa",
    "mf1",
    "miou",
    *(f"{metric}_{name}" for name in CLASS_NAMES for metric in ("acc", "f1", "iou")),
)


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed_everything(seed: int | None) -> dict:
    if seed is None:
        return {
            "seed": None,
            "mode": "Authoritative V12 natural randomness; no explicit seeds or DataLoader generator",
        }
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {
        "seed": seed,
        "mode": "Python random, NumPy, torch CPU, and torch CUDA seeds fixed; cuDNN benchmark disabled; cuDNN deterministic enabled",
    }


def _prepare_run(config) -> Path:
    run_dir = config.run_dir.resolve()
    if run_dir.exists() and not (config.allow_existing or config.resume_checkpoint):
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    for child in ("checkpoints", "metrics", "diagnostics"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "config_resolved.json", config.to_dict())
    root = Path(__file__).resolve().parents[1]
    authoritative_sources = {
        "train.py": Path("C:/Users/vladimir/Downloads/train.py"),
        "utils.py": Path("C:/Users/vladimir/Downloads/utils.py"),
    }
    _write_json(run_dir / "environment.json", {
        "python": sys.version,
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "randomness": _seed_everything(config.seed),
        "authoritative_training_reference": {
            name: {"path": str(path), "sha256": _sha256(path) if path.is_file() else None}
            for name, path in authoritative_sources.items()
        },
        "source_sha256": {name: _sha256(root / name) for name in ("train.py", "utils.py", "UNetFormer_MMSAM.py")},
    })
    return run_dir


def _build_model(config, classes):
    return UNetFormer(
        decode_channels=config.decode_channels,
        num_classes=classes,
        use_hq_proj=config.use_hq_projection,
        peft_method=config.peft_method,
        vit_scale=config.vit_scale,
        injection_blocks=config.injection_blocks,
        injection_targets=config.injection_targets,
        mrcd_radius=config.mrcd_radius,
        mrcd_reduction=config.mrcd_reduction,
        mrcd_eps=config.mrcd_eps,
    )


def _tensor_stats(value: torch.Tensor) -> dict[str, float]:
    return {
        "mean": float(value.mean()),
        "std": float(value.std()),
        "min": float(value.min()),
        "max": float(value.max()),
    }


def _write_mrcd_diagnostics(model: torch.nn.Module, path: Path) -> None:
    module = getattr(getattr(model, "decoder", None), "mrcd", None)
    values = getattr(module, "last_diagnostics", {}) if module is not None else {}
    if not values:
        return
    report = {
        "low_rms": _tensor_stats(values["low_rms"]),
        "mid_rms": _tensor_stats(values["mid_rms"]),
        "high_rms": _tensor_stats(values["high_rms"]),
        "low_ratio": _tensor_stats(values["low_ratio"]),
        "mid_ratio": _tensor_stats(values["mid_ratio"]),
        "high_ratio": _tensor_stats(values["high_ratio"]),
        "content_gap": _tensor_stats(values["content_gap"]),
        "gamma": _tensor_stats(values["gamma"]),
        "beta": _tensor_stats(values["beta"]),
        "raw_modulation": _tensor_stats(values["raw_modulation"]),
        "modulation": _tensor_stats(values["modulation"]),
        "alpha": float(values["alpha"]),
        "effective_modulation_abs_mean": float((values["alpha"] * values["modulation"]).abs().mean()),
        "identity_error": float(values["identity_error"]),
    }
    _write_json(path, report)


def _v12_loss(logits, target, class_weights, criterion):
    pixel_loss = criterion(logits, target)
    safe_target = target.clone()
    safe_target[safe_target >= len(class_weights)] = 0
    return (pixel_loss * class_weights[safe_target].to(logits.device)).mean()


def _masked_dice_loss(logits, target, classes, ignore_index, eps=1e-6):
    valid = target != ignore_index
    safe_target = target.masked_fill(~valid, 0)
    probabilities = torch.softmax(logits, dim=1)
    one_hot = torch.nn.functional.one_hot(safe_target, num_classes=classes).permute(0, 3, 1, 2).float()
    mask = valid.unsqueeze(1)
    probabilities = probabilities * mask
    one_hot = one_hot * mask
    dimensions = (0, 2, 3)
    intersection = (probabilities * one_hot).sum(dimensions)
    denominator = probabilities.sum(dimensions) + one_hot.sum(dimensions)
    present = one_hot.sum(dimensions) > 0
    dice = (2 * intersection + eps) / (denominator + eps)
    return 1.0 - dice[present].mean()


def _training_loss(logits, target, class_weights, criterion, config):
    ce_loss = _v12_loss(logits, target, class_weights, criterion)
    if config.dice_loss_weight == 0:
        return ce_loss, ce_loss.detach(), torch.zeros_like(ce_loss.detach())
    dice_loss = _masked_dice_loss(logits, target, logits.shape[1], config.ignore_index)
    total = config.ce_loss_weight * ce_loss + config.dice_loss_weight * dice_loss
    return total, ce_loss.detach(), dice_loss.detach()


def _model_summary(model: torch.nn.Module) -> dict:
    groups = {}
    for name, parameter in model.named_parameters():
        group = "image_encoder" if name.startswith(("sam.image_encoder", "image_encoder")) else name.split(".", 1)[0]
        values = groups.setdefault(group, {"total": 0, "trainable": 0})
        values["total"] += parameter.numel()
        if parameter.requires_grad:
            values["trainable"] += parameter.numel()
    return {
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "frozen_parameters": sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad),
        "parameter_groups": groups,
    }


def _flatten_epoch_metrics(epoch, learning_rate, train_loss, metrics):
    row = {
        "epoch": epoch,
        "learning_rate": learning_rate,
        "train_loss": train_loss,
        "train_ce_loss": metrics.get("train_ce_loss", float("nan")),
        "train_dice_loss": metrics.get("train_dice_loss", float("nan")),
        "oa": metrics.get("oa", float("nan")),
        "mf1": metrics.get("mf1", float("nan")),
        "miou": metrics.get("miou", float("nan")),
    }
    for name in CLASS_NAMES:
        values = metrics.get("per_class", {}).get(name, {})
        row[f"acc_{name}"] = values.get("accuracy", float("nan"))
        row[f"f1_{name}"] = values.get("f1", float("nan"))
        row[f"iou_{name}"] = values.get("iou", float("nan"))
    return row


def run_training(config) -> None:
    config.validate()
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    _seed_everything(config.seed)
    run_dir = _prepare_run(config)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, classes, class_weights = build_loaders(config)
    model = _build_model(config, classes).to(device)
    _write_json(run_dir / "model_summary.json", _model_summary(model))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.eta_min)
    class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(
        label_smoothing=config.label_smoothing,
        reduction="none",
        ignore_index=config.ignore_index,
    )
    start_epoch, best_metric = 1, float("-inf")
    if config.resume_checkpoint:
        start_epoch, best_metric = load_checkpoint(config.resume_checkpoint, model, optimizer, scheduler)

    history_path = run_dir / "metrics" / "history.csv"
    with history_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
        if stream.tell() == 0:
            writer.writeheader()
        for epoch in range(start_epoch, config.epochs + 1):
            model.train()
            epoch_learning_rate = optimizer.param_groups[0]["lr"]
            total_loss = 0.0
            total_ce_loss = 0.0
            total_dice_loss = 0.0
            batches = 0
            for batch_index, (rgb, dsm, target) in enumerate(train_loader):
                if config.smoke_batches is not None and batch_index >= config.smoke_batches:
                    break
                optimizer.zero_grad()
                rgb, dsm, target = rgb.to(device), dsm.to(device), target.to(device)
                logits = model(rgb, dsm, mode="Train")
                loss, ce_loss, dice_loss = _training_loss(logits, target, class_weights, criterion, config)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
                optimizer.step()
                total_loss += loss.item()
                total_ce_loss += ce_loss.item()
                total_dice_loss += dice_loss.item()
                batches += 1
            scheduler.step()
            val_metrics = {"miou": float("nan"), "mf1": float("nan")}
            if not config.skip_validation and epoch % config.validate_every == 0:
                val_metrics = evaluate_full_tiles(model, config, device, classes)
            train_loss = total_loss / max(batches, 1)
            metrics = {
                "epoch": epoch,
                "learning_rate": epoch_learning_rate,
                "train_loss": train_loss,
                "train_ce_loss": total_ce_loss / max(batches, 1),
                "train_dice_loss": total_dice_loss / max(batches, 1),
                **val_metrics,
            }
            row = _flatten_epoch_metrics(epoch, metrics["learning_rate"], train_loss, val_metrics)
            writer.writerow(row)
            stream.flush()
            _write_json(run_dir / "metrics" / f"epoch_{epoch:03d}.json", metrics)
            print(
                f"Epoch {epoch}/{config.epochs} loss={train_loss:.6f} "
                f"OA={row['oa']:.6f} mF1={row['mf1']:.6f} mIoU={row['miou']:.6f}",
                flush=True,
            )
            for class_name in CLASS_NAMES:
                values = val_metrics.get("per_class", {}).get(class_name)
                if values:
                    print(
                        f"  {class_name}: Acc={values['accuracy']:.6f} "
                        f"F1={values['f1']:.6f} IoU={values['iou']:.6f}",
                        flush=True,
                    )
            score = metrics["miou"]
            if score == score and score > best_metric:
                best_metric = score
                save_checkpoint(run_dir / "checkpoints" / "best_val.pt", model, optimizer, scheduler, epoch,
                                best_metric, config.to_dict(), metrics)
                _write_json(run_dir / "metrics" / "best_metrics.json", metrics)
            save_checkpoint(run_dir / "checkpoints" / "last.pt", model, optimizer, scheduler, epoch,
                            best_metric, config.to_dict(), metrics)
            _write_mrcd_diagnostics(model, run_dir / "diagnostics" / "mrcd.json")
