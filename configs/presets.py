from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .schema import ExperimentConfig


BACKBONE_PRESETS = {
    "b": ((2, 5, 8, 11), (2, 5, 8)),
    "l": ((5, 11, 17, 23), (5, 11, 17)),
    "h": ((7, 15, 23, 31), (7, 15, 23)),
}

DATASET_PRESETS = {
    "vaihingen": {
        "train_split": ("1", "3", "23", "26", "7", "11", "13", "28", "17", "32", "34", "37"),
        "validation_split": ("5", "21", "15", "30"),
        "test_split": (),
        "epochs": 50,
        "eval_stride": 32,
    },
    "potsdam": {
        "train_split": ("6_10", "7_10", "2_12", "3_11", "2_10", "7_8", "5_10", "3_12",
                        "5_12", "7_11", "7_9", "6_9", "7_7", "4_12", "6_8", "6_12", "6_7", "4_11"),
        "validation_split": ("4_10", "5_11", "2_11", "3_10", "6_11", "7_12"),
        "test_split": (),
        "epochs": 100,
        "eval_stride": 128,
    },
    "jgm": {
        "train_split": (),
        "validation_split": (),
        "test_split": (),
        "epochs": 50,
        "eval_stride": 256,
    },
}


def resolve_backbone_preset(config: ExperimentConfig) -> ExperimentConfig:
    global_blocks, injection_blocks = BACKBONE_PRESETS[config.vit_scale]
    dataset = dict(DATASET_PRESETS[config.dataset])
    if config.dataset == "jgm":
        dataset.update(_resolve_jgm_splits(config))
    updates = {
        "global_attention_blocks": global_blocks,
        "injection_blocks": injection_blocks,
    }
    for key, value in dataset.items():
        if not getattr(config, key):
            updates[key] = value
    resolved = replace(config, **updates)
    resolved.validate()
    return resolved


def _resolve_jgm_splits(config: ExperimentConfig) -> dict[str, tuple[str, ...]]:
    root = Path(config.data_root).resolve() / "JGM" / "image"
    train = tuple(sorted(path.stem for path in (root / "GF2_image_train").glob("*.png")))
    val = tuple(sorted(path.stem for path in (root / "GF2_image_val").glob("*.png")))
    return {
        "train_split": config.train_split or train,
        "validation_split": config.validation_split or val,
    }
