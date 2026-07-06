# Authoritative V12 Training Alignment

The training behavior in this branch is aligned to:

- `C:/Users/vladimir/Downloads/train.py`
- `C:/Users/vladimir/Downloads/utils.py`

The user-confirmed formal batch size is 10, overriding the stale `BATCH_SIZE=4`
line in the provided utility file.

## Formal Vaihingen configuration

| Setting | Value |
|---|---:|
| Batch size | 10 |
| Batches per epoch | 1000 |
| Epochs | 50 |
| Crop size | 256 |
| Evaluation stride | 32 |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 0.01 |
| Scheduler | CosineAnnealingLR |
| Minimum learning rate | 1e-6 |
| Label smoothing | 0.10 |
| Ignore index | 255 |
| Gradient clipping | 1.0 |
| Randomness | Natural runtime randomness; no explicit seeds |
| DataLoader | `drop_last=True`, no shuffle, no explicit generator |

The model construction, pretrained SAM-HQ loading, MMAdapter parameter
selection, decoder initialization, optimizer parameter selection, scheduler
step order, loss calculation, random crop selection, and augmentation behavior
remain aligned with the authoritative V12 code. The intended mathematical
difference is the Relative Dual-Band RMS FAFE module.

The aligned V13 model has 8,192 more trainable parameters than V12
(21,204,648 versus 21,196,456), entirely from the intended RDB-RMS descriptor
input expansion. All other trainable parameter groups retain the V12 structure.

## Epoch metrics

Every epoch writes:

- `metrics/history.csv`: flat metrics for easy plotting
- `metrics/epoch_NNN.json`: complete metrics and confusion matrix
- `metrics/best_metrics.json`: complete metrics for the selected checkpoint

Only label value 255 is excluded from the training loss. Clutter remains class
index 5 and participates normally in training, prediction, and generated label
maps. Per-class accuracy, F1, and IoU are recorded for all six classes. OA,
mF1, and mIoU exclude clutter.
