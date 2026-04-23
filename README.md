# Plant Leaves Super-Resolution (4x)

A deep learning pipeline for 4x blind super-resolution of degraded plant leaf
images. Takes 32x32 low-resolution inputs (with JPEG compression artifacts and
sensor noise) and reconstructs 128x128 high-resolution outputs.

> **Ranked 12 / 866 (top 1.4%)** · MAE: 15.899

## Problem

Drones and low-cost mobile sensors capture crop leaf images for automated disease
detection. Hardware limitations, thermal sensor noise, and aggressive cellular
compression produce degraded 32x32 inputs that are unusable for classification.
The task is to reconstruct the high-frequency biological textures (veins, chlorosis,
necrotic lesions) at 4x resolution without hallucinating fake symptoms.

- Training data: 1,642 paired LR/HR images
- Test data: 495 LR images
- Evaluation metric: Mean Absolute Error (MAE) on pixel values [0, 255]
- Constraint: random initialization only, no pretrained weights for the task

## Approach

Residual-in-Residual Dense Block network (RRDBNet) trained from scratch with
Charbonnier loss. Multi-seed ensemble with width diversity.

![Architecture](assets/architecture.png)

### Key design choices

- **RRDBNet** as the backbone (the generator from the ESRGAN GAN architecture).
  Dense feature reuse within blocks, residual scaling of 0.2 at multiple levels.
  23 RRDBs with 64 or 96 features per block.

- **Charbonnier loss** (smooth L1 approximation). Close to L1, which aligns
  with the MAE metric.

- **Full-data training** — 1,642 pairs used for training with no validation split.
  The small held-out validation set (164 images) had a 1.7-point gap to the
  leaderboard, so optimizing it overfits to that specific subset.

- **EMA weights** (decay 0.999) with standard warmup schedule. Applied at
  inference time for stability.

- **Augmentations**: horizontal/vertical flip, 90-degree rotation, RGB channel
  permutation (label-preserving). No CutBlur, no synthetic degradation, no
  regularization — these hurt MAE on this dataset.

- **Multi-seed ensemble** with architecture width diversity:
  - 3 seeds at standard width (64 features, 16.9M params)
  - 2 seeds trained on full data at standard width
  - 3 seeds at wider width (96 features, 25.7M params)
  - 3 SWA soups (late-training snapshot averaging, one per wider seed)
  - Uniform-weight pixel-space averaging across all 11 members

- **Test-time augmentation**: 8-way D4 symmetry (4 rotations x 2 flips) with
  mean aggregation at inference.

### What didn't work

Starting point before ensemble: ~16.10 MAE (single standard-width RRDBNet seed)

| Experiment | vs competition baseline (17.35) | Why |
|---|---|---|
| DropPath + AdamW + weight decay | -0.21 MAE | Regularization hurts on small clean dataset |
| CutBlur augmentation | -0.20 MAE | Adds noise the test distribution doesn't have |
| K-fold cross-validation ensemble | No gain | Same architecture, same recipe: no diversity |
| Pixel-wise median TTA (vs mean) | -0.07 MAE | Median quantization artifacts on clean predictions |
| 48-way TTA (D4 x RGB permutations) | -0.07 MAE | Model not fully RGB-equivariant, extra variants add noise |
