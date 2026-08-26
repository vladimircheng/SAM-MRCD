from __future__ import annotations

import importlib
import os

import torch


def build_loaders(config):
    utils = importlib.import_module("utils")
    dataset_name = {
        "jgm": "DGM",
        "whu-opt-sar": "WHU-OPT-SAR",
    }.get(config.dataset, config.dataset.capitalize())
    utils.DATASET = dataset_name
    utils.FOLDER = os.path.abspath(config.data_root).replace("\\", "/") + "/"
    utils.WINDOW_SIZE = (config.crop_size, config.crop_size)
    utils.BATCH_SIZE = config.batch_size
    utils.CACHE = config.cache_dataset
    _configure_paths(utils, config.dataset)

    train_set = utils.ISPRS_dataset(list(config.train_split), cache=config.cache_dataset, augmentation=True)
    val_set = utils.ISPRS_dataset(list(config.validation_split), cache=config.cache_dataset, augmentation=False)
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=config.batch_size,
        drop_last=True,
        num_workers=config.num_workers,
    )
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=config.batch_size, drop_last=False, num_workers=config.num_workers
    )
    return train_loader, val_loader, len(utils.LABELS), utils.WEIGHTS


def _configure_paths(utils, dataset: str) -> None:
    if dataset == "vaihingen":
        root = utils.FOLDER + "Vaihingen/"
        utils.DATA_FOLDER = root + "top/top_mosaic_09cm_area{}.tif"
        utils.DSM_FOLDER = root + "dsm/dsm_09cm_matching_area{}.tif"
        utils.LABEL_FOLDER = root + "gts_for_participants/top_mosaic_09cm_area{}.tif"
        utils.ERODED_FOLDER = root + "gts_eroded_for_participants/top_mosaic_09cm_area{}_noBoundary.tif"
    elif dataset == "potsdam":
        root = utils.FOLDER + "Potsdam/"
        utils.DATA_FOLDER = root + "4_Ortho_RGBIR/top_potsdam_{}_RGBIR.tif"
        utils.DSM_FOLDER = root + "1_DSM_normalisation/dsm_potsdam_{}_normalized_lastools.jpg"
        utils.LABEL_FOLDER = root + "5_Labels_for_participants/top_potsdam_{}_label.tif"
        utils.ERODED_FOLDER = root + "5_Labels_for_participants_no_Boundary/top_potsdam_{}_label_noBoundary.tif"
    elif dataset == "jgm":
        root = utils.FOLDER + "JGM/"
        utils.DATA_FOLDER = root + "image/GF2_image_val/{}.png"
        utils.DSM_FOLDER = root + "dsm/GF2_image_val/{}.png"
        utils.LABEL_FOLDER = root + "label/GF2_label_val/{}.png"
        utils.ERODED_FOLDER = root + "label/GF2_label_val/{}.png"
        utils.LABELS = ["other", "built-up", "cropland", "vegetation", "water", "mountain"]
        utils.N_CLASSES = len(utils.LABELS)
        utils.WEIGHTS = torch.tensor([3.0, 1.5, 0.5, 4.0, 8.0, 0.5], dtype=torch.float32)
        utils.palette = {
            0: (0, 0, 0),
            1: (255, 0, 0),
            2: (255, 255, 0),
            3: (0, 255, 0),
            4: (0, 0, 255),
            5: (160, 82, 42),
        }
        utils.invert_palette = {v: k for k, v in utils.palette.items()}
    elif dataset == "whu-opt-sar":
        root = utils.FOLDER + "whu-opt-sar/"
        utils.DATA_FOLDER = root + "optical/{}"
        utils.DSM_FOLDER = root + "sar/{}"
        utils.LABEL_FOLDER = root + "lbl/{}"
        utils.ERODED_FOLDER = utils.LABEL_FOLDER
        utils.LABELS = ["farmland", "city", "village", "water", "forest", "road", "others"]
        utils.N_CLASSES = len(utils.LABELS)
        utils.WEIGHTS = torch.ones(utils.N_CLASSES, dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
