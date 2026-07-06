from __future__ import annotations

import itertools

import numpy as np
import torch
from skimage import io


CLASS_NAMES = ("roads", "buildings", "low_vegetation", "trees", "cars", "clutter")


def metrics_from_confusion(confusion: np.ndarray, evaluated_classes: int = 5, class_names=None) -> dict:
    class_names = tuple(class_names or CLASS_NAMES)
    tp = np.diag(confusion).astype(np.float64)
    fp = confusion.sum(0) - tp
    fn = confusion.sum(1) - tp
    class_total = confusion.sum(1)
    accuracy = np.divide(tp, class_total, out=np.zeros_like(tp), where=class_total != 0)
    iou = tp / np.maximum(tp + fp + fn, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    principal = slice(0, evaluated_classes)
    oa = float(tp[principal].sum() / max(class_total[principal].sum(), 1))
    per_class = {}
    for index, name in enumerate(class_names[:confusion.shape[0]]):
        per_class[name] = {
            "accuracy": float(accuracy[index]),
            "f1": float(f1[index]),
            "iou": float(iou[index]),
            "support": int(class_total[index]),
        }
    return {
        "oa": oa,
        "miou": float(np.nanmean(iou[:evaluated_classes])),
        "mf1": float(np.nanmean(f1[:evaluated_classes])),
        "evaluated_classes": list(class_names[:evaluated_classes]),
        "excluded_from_totals": list(class_names[evaluated_classes:confusion.shape[0]]),
        "per_class": per_class,
        "per_class_accuracy": accuracy.tolist(),
        "per_class_iou": iou.tolist(),
        "per_class_f1": f1.tolist(),
        "confusion_matrix": confusion.tolist(),
    }


def _sliding_window(height: int, width: int, step: int, size: int):
    for x in range(0, height, step):
        x = min(x, height - size)
        for y in range(0, width, step):
            y = min(y, width - size)
            yield x, y, size, size


def _chunks(iterable, size):
    iterator = iter(iterable)
    while chunk := tuple(itertools.islice(iterator, size)):
        yield chunk


def _convert_from_color(image: np.ndarray, invert_palette: dict) -> np.ndarray:
    labels = np.zeros(image.shape[:2], dtype=np.uint8)
    for color, class_index in invert_palette.items():
        labels[np.all(image == np.asarray(color).reshape(1, 1, 3), axis=2)] = class_index
    labels[labels == len(CLASS_NAMES)] = 255
    return labels


def _potsdam_dsm_id(tile_id: str) -> str:
    row, column = tile_id.split("_")
    return f"{int(row):02d}_{int(column):02d}"


@torch.no_grad()
def evaluate_full_tiles(model, config, device, classes: int):
    import utils

    model.eval()
    confusion = np.zeros((classes, classes), dtype=np.int64)
    for tile_id in config.validation_split:
        rgb = io.imread(utils.DATA_FOLDER.format(tile_id))
        rgb = np.asarray(rgb[..., :3], dtype=np.float32) / 255.0
        dsm_id = _potsdam_dsm_id(tile_id) if config.dataset == "potsdam" else tile_id
        dsm = np.asarray(io.imread(utils.DSM_FOLDER.format(dsm_id)), dtype=np.float32)
        if dsm.ndim == 3:
            dsm = dsm[..., 0]
        dsm = (dsm - dsm.min()) / (dsm.max() - dsm.min())
        target = _convert_from_color(io.imread(utils.ERODED_FOLDER.format(tile_id)), utils.invert_palette)
        prediction_sum = np.zeros((*rgb.shape[:2], classes))
        windows = _sliding_window(rgb.shape[0], rgb.shape[1], config.eval_stride, config.crop_size)
        for coordinates in _chunks(windows, config.batch_size):
            rgb_patches = np.asarray(
                [np.copy(rgb[x:x + w, y:y + h]).transpose(2, 0, 1) for x, y, w, h in coordinates]
            )
            dsm_patches = np.asarray([np.copy(dsm[x:x + w, y:y + h]) for x, y, w, h in coordinates])
            logits = model(
                torch.from_numpy(rgb_patches).to(device),
                torch.from_numpy(dsm_patches).to(device),
                mode="Test",
            ).cpu().numpy()
            for output, (x, y, w, h) in zip(logits, coordinates):
                prediction_sum[x:x + w, y:y + h] += output.transpose(1, 2, 0)
        prediction = prediction_sum.argmax(-1)
        valid = target < classes
        indices = target[valid].astype(np.int64) * classes + prediction[valid].astype(np.int64)
        confusion += np.bincount(indices, minlength=classes * classes).reshape(classes, classes)
    evaluated_classes = min(classes, 5) if config.dataset in {"vaihingen", "potsdam"} else classes
    return metrics_from_confusion(confusion, evaluated_classes=evaluated_classes, class_names=getattr(utils, "LABELS", None))
