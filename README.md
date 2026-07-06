# Net_Pre_V14 MRCD-Tanh Training Code

This repository snapshot contains the stable V14 training code for the
MMAdapter + MRCD-Tanh experiments on Vaihingen and Potsdam.

The upload intentionally includes only model/training related code:

- `train.py`: command-line training entry point.
- `configs/`: experiment schema and backbone presets.
- `engine/`: training loop, checkpointing, data loader construction, evaluation.
- `UNetFormer_MMSAM.py`: UNetFormer + SAM backbone + MRCD-Tanh decoder path.
- `utils.py`: dataset utilities and patch sampling.
- `MedSAM/`: minimal SAM/model components required by `UNetFormer_MMSAM.py`.
- `tests/`: focused unit tests for config, labels, MRCD, and loss behavior.
- `diagnostics/`: reproducibility and MRCD diagnostic scripts.

Large artifacts are intentionally excluded:

- datasets
- `runs/`
- checkpoints such as `.pt`, `.pth`, `.ckpt`
- Python bytecode caches

## Stable Baseline Command

Vaihingen ViT-B, MRCD-Tanh, 256x256, seed 3407:

```powershell
conda run -n test python -u train.py `
  --experiment-name vaihingen_mmadapter_vit_b_mrcd_tanh_only_v14_r2_256_stride32_b10_seed3407_ce07_dice03_run01 `
  --dataset vaihingen `
  --vit-scale b `
  --peft-method adapter `
  --batch-size 10 `
  --crop-size 256 `
  --eval-stride 32 `
  --epochs 50 `
  --learning-rate 1e-4 `
  --label-smoothing 0.10 `
  --ignore-index 255 `
  --ce-loss-weight 0.7 `
  --dice-loss-weight 0.3 `
  --mrcd-radius 2 `
  --mrcd-reduction 4 `
  --seed 3407 `
  --data-root ../datasets
```

Potsdam ViT-L, MRCD-Tanh, 256x256, seed 3407:

```powershell
conda run -n test python -u train.py `
  --experiment-name potsdam_mmadapter_vit_l_mrcd_tanh_only_v14_r2_256_stride128_b10_seed3407_ce07_dice03_run01 `
  --dataset potsdam `
  --vit-scale l `
  --peft-method adapter `
  --batch-size 10 `
  --crop-size 256 `
  --eval-stride 128 `
  --epochs 50 `
  --learning-rate 1e-4 `
  --label-smoothing 0.10 `
  --ignore-index 255 `
  --ce-loss-weight 0.7 `
  --dice-loss-weight 0.3 `
  --mrcd-radius 2 `
  --mrcd-reduction 4 `
  --seed 3407 `
  --data-root ../datasets
```

## Notes

- `--mrcd-radius 2` and `--mrcd-reduction 4` are the current stable defaults
  for the 256x256 crop experiments.
- `--ce-loss-weight 0.7 --dice-loss-weight 0.3` is the preferred loss ratio.
- Checkpoints and pretrained weights are not included in this repository.

