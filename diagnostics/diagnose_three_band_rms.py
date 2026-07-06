from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_content_gap_semantics import label_fractions, linear_cka, load_model


LAYERS = ("freq_enhance_3", "freq_enhance_4")
CLASS_NAMES = ("roads", "buildings", "low_vegetation", "trees", "cars", "clutter")


def band_masks(x: torch.Tensor, radius: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    height, width = x.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.arange(height, device=x.device),
        torch.arange(width, device=x.device),
        indexing="ij",
    )
    distance = torch.sqrt((yy - height // 2) ** 2 + (xx - width // 2) ** 2)
    low = distance <= radius
    mid = (distance > radius) & (distance <= radius * 2)
    high = distance > radius * 2
    return (
        low.to(dtype=x.dtype).unsqueeze(0).unsqueeze(0),
        mid.to(dtype=x.dtype).unsqueeze(0).unsqueeze(0),
        high.to(dtype=x.dtype).unsqueeze(0).unsqueeze(0),
    )


def band_rms_descriptors(x: torch.Tensor, radius: int, eps: float) -> dict[str, torch.Tensor]:
    spectrum = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))
    masks = dict(zip(("low", "mid", "high"), band_masks(x, radius)))
    rms = {}
    for name, mask in masks.items():
        spatial = torch.fft.ifft2(
            torch.fft.ifftshift(spectrum * mask, dim=(-2, -1)),
            norm="ortho",
        ).real
        rms[f"{name}_rms"] = torch.sqrt(spatial.square().mean(dim=(-2, -1)) + eps)

    total = rms["low_rms"] + rms["mid_rms"] + rms["high_rms"] + eps
    rms["low_ratio"] = rms["low_rms"] / total
    rms["mid_ratio"] = rms["mid_rms"] / total
    rms["high_ratio"] = rms["high_rms"] / total
    rms["relative_high_original"] = rms["high_rms"] / (rms["high_rms"] + rms["low_rms"] + eps)
    return rms


def pearson_summary(labels: torch.Tensor, descriptor: torch.Tensor, class_count: int) -> dict[str, dict[str, float]]:
    labels = labels[:, :class_count].double()
    descriptor = descriptor.double()
    labels = labels - labels.mean(dim=0, keepdim=True)
    descriptor = descriptor - descriptor.mean(dim=0, keepdim=True)
    labels = labels / labels.std(dim=0, keepdim=True).clamp_min(1e-12)
    descriptor = descriptor / descriptor.std(dim=0, keepdim=True).clamp_min(1e-12)
    corr = labels.T @ descriptor / max(labels.shape[0] - 1, 1)
    summary = {}
    for class_index, class_name in enumerate(CLASS_NAMES[:class_count]):
        values = corr[class_index].abs()
        summary[class_name] = {
            "mean_abs": float(values.mean()),
            "max_abs": float(values.max()),
        }
    return summary


def summarize_layer(labels: torch.Tensor, descriptors: dict[str, torch.Tensor]) -> dict:
    label_sets = {
        "all_classes": labels,
        "excluding_clutter": labels[:, :5],
    }
    result = {}
    for key, descriptor in descriptors.items():
        result[key] = {
            "semantic_cka": {
                label_name: linear_cka(label_tensor, descriptor)
                for label_name, label_tensor in label_sets.items()
            },
            "sample_std_mean": float(descriptor.std(dim=0).mean()),
            "sample_mean": float(descriptor.mean()),
            "sample_std": float(descriptor.std()),
            "class_pearson_abs": {
                "all_classes": pearson_summary(labels, descriptor, labels.shape[1]),
                "excluding_clutter": pearson_summary(labels, descriptor, min(5, labels.shape[1])),
            },
        }
    return result


def diagnose_checkpoint(checkpoint_path: Path, samples: int, seed: int) -> dict:
    config, device, train_loader, classes, model = load_model(checkpoint_path, seed)
    collected = {name: {} for name in LAYERS}
    labels = []
    seen = 0

    def make_hook(layer_name: str):
        def hook(module, inputs):
            if seen >= samples:
                return
            x = inputs[0].detach()
            take = min(x.shape[0], samples - seen)
            descriptors = band_rms_descriptors(x[:take], module.r, module.eps)
            for key, value in descriptors.items():
                collected[layer_name].setdefault(key, []).append(value.cpu())

        return hook

    handles = [getattr(model, name).register_forward_pre_hook(make_hook(name)) for name in LAYERS]
    try:
        with torch.no_grad():
            for rgb, dsm, target in train_loader:
                if seen >= samples:
                    break
                take = min(rgb.shape[0], samples - seen)
                model(rgb[:take].to(device), dsm[:take].to(device), mode="Train")
                labels.append(label_fractions(target[:take], classes, config.ignore_index))
                seen += take
    finally:
        for handle in handles:
            handle.remove()

    labels_tensor = torch.cat(labels)
    report = {
        "checkpoint": str(checkpoint_path),
        "samples": seen,
        "classes": CLASS_NAMES[:classes],
        "layers": {},
    }
    for name in LAYERS:
        descriptors = {key: torch.cat(parts) for key, parts in collected[name].items()}
        layer = summarize_layer(labels_tensor, descriptors)
        ordered_by_cka = sorted(
            (
                (key, value["semantic_cka"]["excluding_clutter"])
                for key, value in layer.items()
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        layer["_ranking_by_semantic_cka_excluding_clutter"] = [
            {"descriptor": key, "cka": value}
            for key, value in ordered_by_cka
        ]
        report["layers"][name] = layer
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260617)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = {
        "samples_requested": args.samples,
        "seed": args.seed,
        "checkpoints": [
            diagnose_checkpoint(checkpoint.resolve(), args.samples, args.seed)
            for checkpoint in args.checkpoint
        ],
    }
    text = json.dumps(report, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
