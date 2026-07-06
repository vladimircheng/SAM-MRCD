from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CODE_FILES = (
    "train.py",
    "utils.py",
    "UNetFormer_MMSAM.py",
    "configs/schema.py",
    "configs/presets.py",
    "engine/data.py",
    "engine/evaluator.py",
    "engine/trainer.py",
    "engine/checkpointing.py",
)

VAIHINGEN_SPLITS = {
    "train": ("1", "3", "23", "26", "7", "11", "13", "28", "17", "32", "34", "37"),
    "val": ("5", "21", "15", "30"),
}

ISPRS_PALETTE = {
    0: (255, 255, 255),
    1: (0, 0, 255),
    2: (0, 255, 255),
    3: (0, 255, 0),
    4: (255, 255, 0),
    5: (255, 0, 0),
    6: (0, 0, 0),
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_records(base: Path, files: list[Path]) -> tuple[list[dict[str, Any]], str]:
    records = []
    aggregate = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(base).as_posix().lower()):
        stat = path.stat()
        rel = path.relative_to(base).as_posix()
        file_hash = sha256_file(path)
        record = {
            "path": rel,
            "size": stat.st_size,
            "sha256": file_hash,
        }
        records.append(record)
        aggregate.update(rel.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(str(stat.st_size).encode("ascii"))
        aggregate.update(b"\0")
        aggregate.update(file_hash.encode("ascii"))
        aggregate.update(b"\n")
    return records, aggregate.hexdigest()


def code_fingerprints(project_root: Path) -> dict[str, Any]:
    files = [project_root / rel for rel in CODE_FILES if (project_root / rel).is_file()]
    records, aggregate = hash_records(project_root, files)
    missing = [rel for rel in CODE_FILES if not (project_root / rel).is_file()]
    return {
        "root": str(project_root),
        "aggregate_sha256": aggregate,
        "missing": missing,
        "files": records,
    }


def dataset_fingerprints(vaihingen_root: Path) -> dict[str, Any]:
    files = [path for path in vaihingen_root.rglob("*") if path.is_file()]
    records, aggregate = hash_records(vaihingen_root, files)
    by_top_level: dict[str, dict[str, Any]] = {}
    for record in records:
        top = record["path"].split("/", 1)[0]
        entry = by_top_level.setdefault(top, {"count": 0, "bytes": 0, "aggregate_input": []})
        entry["count"] += 1
        entry["bytes"] += record["size"]
        entry["aggregate_input"].append(record)
    for entry in by_top_level.values():
        digest = hashlib.sha256()
        for record in entry.pop("aggregate_input"):
            digest.update(record["path"].encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(record["size"]).encode("ascii"))
            digest.update(b"\0")
            digest.update(record["sha256"].encode("ascii"))
            digest.update(b"\n")
        entry["aggregate_sha256"] = digest.hexdigest()
    return {
        "root": str(vaihingen_root),
        "file_count": len(records),
        "total_bytes": sum(record["size"] for record in records),
        "aggregate_sha256": aggregate,
        "by_top_level": by_top_level,
        "files": records,
    }


def label_counts(vaihingen_root: Path) -> dict[str, Any]:
    try:
        import numpy as np
        from skimage import io
    except Exception as exc:  # pragma: no cover - diagnostic fallback
        return {"error": f"label count dependencies unavailable: {exc}"}

    invert_palette = {value: key for key, value in ISPRS_PALETTE.items()}

    def convert_from_color(image: Any) -> Any:
        labels = np.zeros(image.shape[:2], dtype=np.uint8)
        for color, class_index in invert_palette.items():
            labels[np.all(image == np.asarray(color).reshape(1, 1, 3), axis=2)] = class_index
        labels[labels == len(ISPRS_PALETTE) - 1] = 255
        return labels

    result: dict[str, Any] = {}
    for split, ids in VAIHINGEN_SPLITS.items():
        counts = {str(index): 0 for index in range(6)}
        counts["255"] = 0
        per_tile = {}
        for tile_id in ids:
            path = vaihingen_root / "gts_eroded_for_participants" / f"top_mosaic_09cm_area{tile_id}_noBoundary.tif"
            labels = convert_from_color(io.imread(path))
            tile_counts = {}
            for class_id in (0, 1, 2, 3, 4, 5, 255):
                value = int((labels == class_id).sum())
                tile_counts[str(class_id)] = value
                counts[str(class_id)] += value
            per_tile[tile_id] = tile_counts
        result[split] = {
            "counts": counts,
            "per_tile": per_tile,
            "total_pixels": sum(counts.values()),
        }
    return result


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        import torch

        info["torch"] = {
            "version": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as exc:  # pragma: no cover - diagnostic fallback
        info["torch_error"] = str(exc)
    try:
        import numpy as np

        info["numpy"] = np.__version__
    except Exception as exc:  # pragma: no cover
        info["numpy_error"] = str(exc)
    try:
        import skimage

        info["skimage"] = skimage.__version__
    except Exception as exc:  # pragma: no cover
        info["skimage_error"] = str(exc)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Hash Net_Pre_V13 code and Vaihingen data for reproduction checks.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[2] / "datasets")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-label-counts", action="store_true")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    vaihingen_root = (args.data_root.resolve() / "Vaihingen")
    report = {
        "schema_version": 1,
        "environment": environment_info(),
        "code": code_fingerprints(project_root),
        "vaihingen_dataset": dataset_fingerprints(vaihingen_root),
    }
    if not args.no_label_counts:
        report["vaihingen_label_counts"] = label_counts(vaihingen_root)

    output = args.output or project_root / "diagnostics" / "vaihingen_repro_hash.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {output}")
    print(f"code.aggregate_sha256={report['code']['aggregate_sha256']}")
    print(f"vaihingen_dataset.aggregate_sha256={report['vaihingen_dataset']['aggregate_sha256']}")
    for name, values in sorted(report["vaihingen_dataset"]["by_top_level"].items()):
        print(f"vaihingen_dataset.{name}.aggregate_sha256={values['aggregate_sha256']}")


if __name__ == "__main__":
    main()
