from __future__ import annotations

import argparse
from dataclasses import replace

from configs.presets import resolve_backbone_preset
from configs.schema import ExperimentConfig
from engine.trainer import run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TriRMS-SAM (V14)")
    parser.add_argument("--experiment-name", default=ExperimentConfig.experiment_name)
    parser.add_argument(
        "--dataset",
        choices=("vaihingen", "potsdam", "whu-opt-sar"),
        default="vaihingen",
    )
    parser.add_argument("--vit-scale", choices=("b", "l", "h"), default="b")
    parser.add_argument("--peft-method", choices=("adapter", "lora"), default="adapter")
    parser.add_argument("--decode-channels", type=int, default=ExperimentConfig.decode_channels)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=ExperimentConfig.batch_size)
    parser.add_argument("--crop-size", type=int, default=ExperimentConfig.crop_size)
    parser.add_argument("--eval-stride", type=int)
    parser.add_argument("--learning-rate", type=float, default=ExperimentConfig.learning_rate)
    parser.add_argument("--label-smoothing", type=float, default=ExperimentConfig.label_smoothing)
    parser.add_argument("--ignore-index", type=int, default=ExperimentConfig.ignore_index)
    parser.add_argument("--ce-loss-weight", type=float, default=ExperimentConfig.ce_loss_weight)
    parser.add_argument("--dice-loss-weight", type=float, default=ExperimentConfig.dice_loss_weight)
    parser.add_argument("--data-root", default=ExperimentConfig.data_root)
    parser.add_argument("--checkpoint-dir", default="runs")
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--seed", type=int, default=ExperimentConfig.seed)
    parser.add_argument("--smoke-batches", type=int)
    parser.add_argument("--skip-validation", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        experiment_name=args.experiment_name,
        dataset=args.dataset,
        vit_scale=args.vit_scale,
        peft_method=args.peft_method,
        decode_channels=args.decode_channels,
        batch_size=args.batch_size,
        crop_size=args.crop_size,
        # Zero lets the dataset preset supply its stride; an explicit CLI
        # value remains authoritative.
        eval_stride=args.eval_stride or 0,
        learning_rate=args.learning_rate,
        label_smoothing=args.label_smoothing,
        ignore_index=args.ignore_index,
        ce_loss_weight=args.ce_loss_weight,
        dice_loss_weight=args.dice_loss_weight,
        data_root=args.data_root,
        checkpoint_dir=args.checkpoint_dir,
        resume_checkpoint=args.resume_checkpoint,
        allow_existing=args.allow_existing,
        seed=args.seed,
        smoke_batches=args.smoke_batches,
        skip_validation=args.skip_validation,
    )
    config = resolve_backbone_preset(config)
    if args.epochs is not None:
        config = replace(config, epochs=args.epochs)
    run_training(config)


if __name__ == "__main__":
    main()
