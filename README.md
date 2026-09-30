# TriRMS-SAM

Training code for TriRMS-SAM, a dual-modal remote-sensing semantic
segmentation model built on SAM-HQ and UNetFormer. The repository supports
Vaihingen (IRRG + DSM), Potsdam (RGBIR + DSM), and WHU-OPT-SAR
(optical + SAR).

## Released Architecture

The release contains one fixed model path:

```text
dual-modal SAM encoder
  -> multi-scale feature fusion
  -> HQ intermediate-feature residual projection
  -> low/mid/high RMS descriptor at decoder stage D4
  -> condition MLP -> gamma/beta
  -> GroupNorm + tanh
  -> zero-initialized alpha residual modulation
  -> UNetFormer decoder
```

The MRCD descriptor does not use global average pooling. Its radius is fixed
to 2 and its MLP reduction ratio is fixed to 4. HQ projection, D4 placement,
the complete affine modulation, and tanh are always enabled. Structural
ablation switches, alternative MRCD variants, probes, and visualization code
are not included.

## Tested Environment

The current release was verified with:

| Component | Version |
|---|---|
| Operating system | Windows 11 |
| Python | 3.12.13 |
| PyTorch | 2.12.1+cu132 |
| TorchVision | 0.27.1+cu132 |
| CUDA runtime | 13.2 |
| timm | 1.0.27 |
| einops | 0.8.2 |
| NumPy | 2.5.0 |
| scikit-image | 0.26.0 |
| scikit-learn | 1.9.0 |
| Pillow | 12.3.0 |

Create and activate the Conda environment:

```powershell
conda create -n test python=3.12 -y
conda activate test
```

Install the PyTorch build suitable for the local GPU and CUDA driver using
the [official PyTorch installer](https://pytorch.org/get-started/locally/),
then install the remaining pinned dependencies:

```powershell
python -m pip install -r requirements.txt
```

Verify the environment:

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
python -m unittest discover -s tests -v
```

## SAM-HQ Checkpoints

The pretrained SAM-HQ weights are not included. Download the required
checkpoint from the official [SysCV/sam-hq repository](https://github.com/SysCV/sam-hq).
Place the weights in `SAM-HQ/` inside the repository root:

```text
TriRMS-SAM/
  train.py
  SAM-HQ/
    sam_hq_vit_b.pth
    sam_hq_vit_l.pth
    sam_hq_vit_h.pth
  datasets/
```

To keep the weights elsewhere, set `NET_PRE_SAM_HQ_ROOT` in the same
PowerShell session before training:

```powershell
$env:NET_PRE_SAM_HQ_ROOT = "weights/SAM-HQ"
```

This example resolves to `TriRMS-SAM/weights/SAM-HQ/`. Relative weight paths
are resolved from the repository root, even when Python is launched elsewhere.
An absolute path on any drive or operating system is also accepted. No
environment variable is needed for the default `TriRMS-SAM/SAM-HQ/` layout.
Only the checkpoint corresponding to `--vit-scale` is required.

## Dataset Layout

By default, place the datasets in `TriRMS-SAM/datasets/` and run training
from the repository root. To use another location, pass its relative or
absolute path through `--data-root` (relative data paths use the current
working directory):

```text
datasets/
  Vaihingen/
    top/
    dsm/
    gts_for_participants/
    gts_eroded_for_participants/
  Potsdam/
    4_Ortho_RGBIR/
    1_DSM_normalisation/
    5_Labels_for_participants/
    5_Labels_for_participants_no_Boundary/
  whu-opt-sar/
    optical/
    sar/
    lbl/
```

The train/evaluation tile splits are defined in `configs/presets.py`.
WHU-OPT-SAR uses the fixed 80/20 split. All seven WHU labels participate in
training; only during full-tile evaluation are `Other` ground-truth pixels
excluded, so OA, mF1, and mIoU are reported over the other six classes.

## Training

Run commands from the repository root in PowerShell. The defaults are seed
3407 and CE/Dice weights of 0.7/0.3.

### Vaihingen: ViT-B + MMAdapter

```powershell
conda run -n test python -u train.py `
  --experiment-name vaihingen_vit_b_adapter_seed3407 `
  --dataset vaihingen `
  --vit-scale b `
  --peft-method adapter `
  --decode-channels 128 `
  --batch-size 10 `
  --crop-size 256 `
  --eval-stride 32 `
  --epochs 50 `
  --learning-rate 1e-4 `
  --label-smoothing 0.10 `
  --ignore-index 255 `
  --ce-loss-weight 0.7 `
  --dice-loss-weight 0.3 `
  --seed 3407 `
  --data-root datasets
```

### Potsdam: ViT-L + MMAdapter

```powershell
conda run -n test python -u train.py `
  --experiment-name potsdam_vit_l_adapter_seed3407 `
  --dataset potsdam `
  --vit-scale l `
  --peft-method adapter `
  --decode-channels 128 `
  --batch-size 10 `
  --crop-size 256 `
  --eval-stride 128 `
  --epochs 50 `
  --learning-rate 1e-4 `
  --label-smoothing 0.10 `
  --ignore-index 255 `
  --ce-loss-weight 0.7 `
  --dice-loss-weight 0.3 `
  --seed 3407 `
  --data-root datasets
```

### WHU-OPT-SAR: ViT-B + MMAdapter

```powershell
conda run -n test python -u train.py `
  --experiment-name whu_opt_sar_vit_b_adapter_seed3407 `
  --dataset whu-opt-sar `
  --vit-scale b `
  --peft-method adapter `
  --decode-channels 128 `
  --batch-size 10 `
  --crop-size 256 `
  --eval-stride 256 `
  --epochs 50 `
  --learning-rate 1e-4 `
  --label-smoothing 0.10 `
  --ignore-index 255 `
  --ce-loss-weight 0.7 `
  --dice-loss-weight 0.3 `
  --seed 3407 `
  --data-root datasets
```

Use `--peft-method lora` for MMLoRA. ViT-H experiments normally use
`--batch-size 8`; reduce it further if GPU memory is insufficient.

## Resume Training

Reuse the original training command and append both options below. Keep the
same model, dataset, crop, optimizer, and loss arguments as the original run.

```powershell
  --resume-checkpoint runs/<experiment-name>/checkpoints/last.pt `
  --allow-existing
```

Each run is written to `runs/<experiment-name>/` and contains resolved
configuration/environment metadata, per-epoch metrics, `last.pt`, and the
best-mIoU checkpoint `best_val.pt`.

## Repository Scope

The repository intentionally contains only training-related source code,
focused tests, and the minimal SAM components required by the model. Datasets,
pretrained weights, run directories, checkpoints, and generated caches are
excluded through `.gitignore`.

`engine/data.py` configures paths and loaders for the three supported datasets.
The root `utils.py` provides their shared dataset class, label conversion,
image reading, and synchronized random crops/augmentation. Training losses
and full-tile metrics are implemented in `engine/trainer.py` and
`engine/evaluator.py`, respectively. Tests are optional development checks;
training does not import or execute them.
