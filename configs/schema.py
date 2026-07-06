from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str = "vaihingen_mmadapter_vit_b_relative_dual_band_rms_aligned_run01"
    checkpoint_dir: str = "runs"
    resume_checkpoint: str | None = None
    allow_existing: bool = False
    device: str = "cuda"
    num_workers: int = 0
    seed: int | None = None

    peft_method: str = "adapter"
    vit_scale: str = "b"
    decode_channels: int = 128
    use_hq_projection: bool = True
    global_attention_blocks: tuple[int, ...] = ()
    injection_blocks: tuple[int, ...] = ()
    injection_targets: tuple[str, ...] = ("res2", "res3", "res4")
    mrcd_radius: int = 2
    mrcd_reduction: int = 4
    mrcd_eps: float = 1e-8

    dataset: str = "vaihingen"
    data_root: str = "../datasets"
    train_split: tuple[str, ...] = ()
    validation_split: tuple[str, ...] = ()
    test_split: tuple[str, ...] = ()
    evaluation_guided: bool = True
    crop_size: int = 256
    eval_stride: int = 32
    batch_size: int = 10
    epochs: int = 50
    learning_rate: float = 1e-4
    optimizer: str = "adamw"
    weight_decay: float = 0.01
    scheduler: str = "cosine_annealing"
    eta_min: float = 1e-6
    gradient_clip_norm: float = 1.0
    label_smoothing: float = 0.10
    ignore_index: int = 255
    ce_loss_weight: float = 0.8
    dice_loss_weight: float = 0.2
    cache_dataset: bool = True
    validate_every: int = 1
    smoke_batches: int | None = None
    skip_validation: bool = False

    def validate(self) -> None:
        if self.dataset not in {"vaihingen", "potsdam", "jgm"}:
            raise ValueError(f"Unsupported dataset: {self.dataset}")
        if self.peft_method not in {"adapter", "lora"}:
            raise ValueError(f"Unsupported PEFT method: {self.peft_method}")
        if self.vit_scale not in {"b", "l", "h"}:
            raise ValueError(f"Unsupported ViT scale: {self.vit_scale}")
        if self.mrcd_radius < 1 or self.mrcd_reduction < 1 or self.mrcd_eps <= 0:
            raise ValueError("MRCD radius/reduction must be positive and eps must be greater than zero")
        if len(self.injection_blocks) != len(self.injection_targets):
            raise ValueError("Injection blocks and targets must have equal lengths")
        if tuple(self.injection_blocks) != tuple(self.global_attention_blocks[:3]):
            raise ValueError("Injection blocks must be the first three global-attention blocks")
        if self.batch_size < 1 or self.epochs < 1 or self.crop_size < 1:
            raise ValueError("Batch size, epochs, and crop size must be positive")
        if self.ce_loss_weight < 0 or self.dice_loss_weight < 0:
            raise ValueError("Loss weights must be non-negative")
        if abs(self.ce_loss_weight + self.dice_loss_weight - 1.0) > 1e-8:
            raise ValueError("CE and Dice loss weights must sum to 1")
        if self.resume_checkpoint and not Path(self.resume_checkpoint).is_file():
            raise FileNotFoundError(self.resume_checkpoint)

    @property
    def run_dir(self) -> Path:
        return Path(self.checkpoint_dir) / self.experiment_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
