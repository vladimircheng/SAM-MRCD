from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.schema import ExperimentConfig
from engine.checkpointing import load_checkpoint
from engine.data import build_loaders
from engine.evaluator import evaluate_full_tiles
from engine.trainer import _build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["normal", "alpha_zero", "alpha_abs", "alpha_negated", "alpha_pos_0p2106", "alpha_neg_0p2106"],
        choices=(
            "normal",
            "alpha_zero",
            "alpha_abs",
            "alpha_negated",
            "alpha_pos_0p2106",
            "alpha_neg_0p2106",
            "alpha_abs_flip_condition",
        ),
    )
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ExperimentConfig(**checkpoint["config"])
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    _, _, classes, _ = build_loaders(config)
    model = _build_model(config, classes).to(device)
    load_checkpoint(str(args.checkpoint), model)
    model.eval()

    mrcd = getattr(model.decoder, "mrcd", None)
    if mrcd is None or not hasattr(mrcd, "alpha"):
        raise RuntimeError("Checkpoint model does not contain an enabled MRCD module")

    original_alpha = mrcd.alpha.detach().clone()
    original_condition_state = copy.deepcopy(mrcd.condition_mlp.state_dict())
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "parameters": {
            "alpha": float(original_alpha),
        },
        "conditions": {},
    }
    with torch.no_grad():
        for mode in args.modes:
            mrcd.condition_mlp.load_state_dict(original_condition_state)
            if mode == "normal":
                mrcd.alpha.copy_(original_alpha)
            elif mode == "alpha_zero":
                mrcd.alpha.zero_()
            elif mode == "alpha_abs":
                mrcd.alpha.copy_(original_alpha.abs())
            elif mode == "alpha_negated":
                mrcd.alpha.copy_(-original_alpha)
            elif mode == "alpha_pos_0p2106":
                mrcd.alpha.fill_(0.2106)
            elif mode == "alpha_neg_0p2106":
                mrcd.alpha.fill_(-0.2106)
            elif mode == "alpha_abs_flip_condition":
                mrcd.alpha.copy_(original_alpha.abs())
                final_linear = mrcd.condition_mlp[2]
                final_linear.weight.mul_(-1)
                final_linear.bias.mul_(-1)
            report["conditions"][mode] = evaluate_full_tiles(model, config, device, classes)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"finished {mode}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2)
    args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
