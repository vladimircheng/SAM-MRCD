from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .schema import ExperimentConfig


WHU_TRAIN_TILES = (
    "NH49E004021.tif",
    "NH49E005014.tif",
    "NH49E005023.tif",
    "NH49E005024.tif",
    "NH49E006011.tif",
    "NH49E006022.tif",
    "NH49E006024.tif",
    "NH49E007013.tif",
    "NH49E007023.tif",
    "NH49E007024.tif",
    "NH49E008014.tif",
    "NH49E008017.tif",
    "NH49E008024.tif",
    "NH49E009014.tif",
    "NH49E009023.tif",
    "NH49E009024.tif",
    "NH49E010014.tif",
    "NH49E010015.tif",
    "NH49E012017.tif",
    "NH49E012018.tif",
    "NH49E012022.tif",
    "NH49E013018.tif",
    "NH49E013023.tif",
    "NH49E014007.tif",
    "NH49E014017.tif",
    "NH49E014021.tif",
    "NH49E014024.tif",
    "NH50E003001.tif",
    "NH50E006001.tif",
    "NH50E006007.tif",
    "NH50E007001.tif",
    "NH50E007003.tif",
    "NH50E007004.tif",
    "NH50E008003.tif",
    "NH50E009001.tif",
    "NH50E009003.tif",
    "NH50E009004.tif",
    "NH50E009006.tif",
    "NH50E010001.tif",
    "NH50E010003.tif",
    "NH50E010004.tif",
    "NH50E011002.tif",
    "NH50E011004.tif",
    "NH50E012001.tif",
    "NH50E012004.tif",
    "NH50E012005.tif",
    "NH50E012008.tif",
    "NH50E013001.tif",
    "NH50E013002.tif",
    "NH50E013005.tif",
    "NI49E021010.tif",
    "NI49E022010.tif",
    "NI49E022011.tif",
    "NI49E022013.tif",
    "NI49E022015.tif",
    "NI49E023017.tif",
    "NI49E024017.tif",
    "NI49E024018.tif",
    "NI49E024019.tif",
    "NI49E024020.tif",
    "NH49E001013.tif",
    "NH49E002014.tif",
    "NH49E004013.tif",
    "NH49E006014.tif",
    "NH49E006017.tif",
    "NH49E007017.tif",
    "NH49E009012.tif",
    "NH49E010016.tif",
    "NH49E010022.tif",
    "NH49E011011.tif",
    "NH49E011017.tif",
    "NH49E012009.tif",
    "NH49E013007.tif",
    "NH49E013021.tif",
    "NH49E014022.tif",
    "NH50E016002.tif",
    "NI49E021011.tif",
    "NI49E021012.tif",
    "NI49E022014.tif",
    "NI49E024013.tif",
)

WHU_TEST_TILES = (
    "NH49E001014.tif",
    "NH49E001017.tif",
    "NH49E002012.tif",
    "NH49E002016.tif",
    "NH49E003014.tif",
    "NH49E003024.tif",
    "NH49E004011.tif",
    "NH49E005011.tif",
    "NH49E005019.tif",
    "NH49E006019.tif",
    "NH49E007014.tif",
    "NH49E008013.tif",
    "NH49E009017.tif",
    "NH49E010020.tif",
    "NH49E011024.tif",
    "NH49E012020.tif",
    "NH49E013010.tif",
    "NH50E007002.tif",
    "NH50E011005.tif",
    "NH50E014003.tif",
)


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
    "whu-opt-sar": {
        "train_split": WHU_TRAIN_TILES,
        # V14 evaluates this official test split after every epoch; no
        # additional validation subset is carved out of the 80 train tiles.
        "validation_split": WHU_TEST_TILES,
        "test_split": WHU_TEST_TILES,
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
