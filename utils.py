"""Dataset loading, label conversion and synchronized random crops.

Runtime paths and dataset settings are populated by engine.data.build_loaders.
"""

import os
import random

import numpy as np
import torch
from PIL import Image
from skimage import io


WINDOW_SIZE = (256, 256)
BATCH_SIZE = 10
CACHE = True
DATASET = None
FOLDER = ""
DATA_FOLDER = ""
DSM_FOLDER = ""
LABEL_FOLDER = ""
ERODED_FOLDER = ""
LABELS = ["roads", "buildings", "low veg.", "trees", "cars", "clutter"]
N_CLASSES = len(LABELS)
WEIGHTS = torch.ones(N_CLASSES)

palette = {
    0: (255, 255, 255),  # Impervious surfaces
    1: (0, 0, 255),      # Buildings
    2: (0, 255, 255),    # Low vegetation
    3: (0, 255, 0),      # Trees
    4: (255, 255, 0),    # Cars
    5: (255, 0, 0),      # Clutter
    6: (0, 0, 0),        # Undefined
}
invert_palette = {color: index for index, color in palette.items()}


def convert_from_color(arr_3d, palette=None):
    """Convert ISPRS RGB labels to class indices."""
    if palette is None:
        palette = invert_palette
    arr_2d = np.zeros(arr_3d.shape[:2], dtype=np.uint8)
    for color, index in palette.items():
        arr_2d[np.all(arr_3d == np.array(color).reshape(1, 1, 3), axis=2)] = index
    return arr_2d


def convert_whu_labels(image):
    """Map WHU source values 10..70 to classes 0..6 and ignore background 0."""
    source = np.asarray(image)
    if source.ndim == 3:
        source = source[..., 0]
    labels = np.full(source.shape, 255, dtype=np.uint8)
    for source_value in range(10, 71, 10):
        labels[source == source_value] = source_value // 10 - 1
    return labels


def read_whu_image(path):
    """Read the dataset's LZW-compressed TIFF files without imagecodecs."""
    with Image.open(path) as image:
        return np.asarray(image).copy()


class ISPRS_dataset(torch.utils.data.Dataset):
    def __init__(self, ids, cache=False, augmentation=True):
        super().__init__()
        if DATASET not in {"Vaihingen", "Potsdam", "WHU-OPT-SAR"}:
            raise ValueError("Configure a supported dataset with engine.data.build_loaders first")
        self.augmentation = augmentation
        self.cache = cache
        self.data_files = [DATA_FOLDER.format(tile) for tile in ids]
        self.label_files = [LABEL_FOLDER.format(tile) for tile in ids]
        if DATASET == "Potsdam":
            self.dsm_files = [
                DSM_FOLDER.format("{:02d}_{:02d}".format(*map(int, tile.split("_"))))
                for tile in ids
            ]
        else:
            self.dsm_files = [DSM_FOLDER.format(tile) for tile in ids]
        for path in self.data_files + self.dsm_files + self.label_files:
            if not os.path.isfile(path):
                raise KeyError(f"{path} is not a file !")
        self.data_cache_ = {}
        self.dsm_cache_ = {}
        self.label_cache_ = {}

    def __len__(self):
        return BATCH_SIZE * 1000

    @classmethod
    def data_augmentation(cls, *arrays, flip=True, mirror=True, rotate=True):
        will_flip = flip and random.random() < 0.5
        will_mirror = mirror and random.random() < 0.5
        k_rot = random.randint(0, 3) if rotate else 0
        results = []
        for array in arrays:
            if will_flip:
                array = array[::-1, :] if array.ndim == 2 else array[:, ::-1, :]
            if will_mirror:
                array = array[:, ::-1] if array.ndim == 2 else array[:, :, ::-1]
            if k_rot > 0:
                array = np.rot90(array, k=k_rot, axes=(0, 1) if array.ndim == 2 else (1, 2))
            results.append(np.copy(array))
        return tuple(results)

    def __getitem__(self, index):
        random_idx = random.randint(0, len(self.data_files) - 1)
        if random_idx in self.data_cache_:
            data = self.data_cache_[random_idx]
        else:
            if DATASET == "Potsdam":
                data = io.imread(self.data_files[random_idx])[:, :, :3]
            else:
                reader = read_whu_image if DATASET == "WHU-OPT-SAR" else io.imread
                data = reader(self.data_files[random_idx])
                if data.ndim == 2:
                    data = np.stack((data,) * 3, axis=-1)
                data = data[..., :3]
            if self.cache:
                self.data_cache_[random_idx] = data

        if random_idx in self.dsm_cache_:
            dsm = self.dsm_cache_[random_idx]
        else:
            reader = read_whu_image if DATASET == "WHU-OPT-SAR" else io.imread
            dsm = np.asarray(reader(self.dsm_files[random_idx]))
            if dsm.ndim == 3:
                dsm = dsm[:, :, 0]
            if DATASET != "WHU-OPT-SAR":
                dsm = np.asarray(dsm, dtype="float32")
                dsm_min, dsm_max = np.min(dsm), np.max(dsm)
                dsm = (dsm - dsm_min) / (dsm_max - dsm_min + 1e-8)
                dsm = np.clip(dsm, 0.0, 1.0)
            if self.cache:
                self.dsm_cache_[random_idx] = dsm

        if random_idx in self.label_cache_:
            label = self.label_cache_[random_idx]
        else:
            if DATASET == "WHU-OPT-SAR":
                label = convert_whu_labels(read_whu_image(self.label_files[random_idx]))
            else:
                label = np.asarray(convert_from_color(io.imread(self.label_files[random_idx])), dtype="int64")
            # Undefined pixels are ignored; clutter/others still participate in training.
            label[label == len(LABELS)] = 255
            if self.cache:
                self.label_cache_[random_idx] = label

        x1, x2, y1, y2 = get_random_pos(label, WINDOW_SIZE)
        data_p = 1 / 255 * np.asarray(data[x1:x2, y1:y2, :3].transpose((2, 0, 1)), dtype="float32")
        dsm_p = dsm[x1:x2, y1:y2]
        label_p = label[x1:x2, y1:y2]
        if DATASET == "WHU-OPT-SAR":
            dsm_p = np.asarray(dsm_p, dtype="float32") / 255.0
        if self.augmentation:
            data_p, dsm_p, label_p = self.data_augmentation(data_p, dsm_p, label_p)
        if data_p.ndim == 3 and data_p.shape[0] != 3:
            data_p = data_p.transpose((2, 0, 1))
        return (torch.from_numpy(data_p).float(),
                torch.from_numpy(dsm_p).float(),
                torch.from_numpy(label_p).long())


def get_random_pos(img, window_shape):
    """Sample a patch using the original training coordinate convention."""
    w, h = window_shape
    height, width = img.shape[-2:]
    x1 = random.randint(0, height - w - 1)
    y1 = random.randint(0, width - h - 1)
    return x1, x1 + w, y1, y1 + h
