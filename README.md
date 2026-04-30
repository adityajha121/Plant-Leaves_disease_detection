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
| Warm-restart fine-tuning | -0.07 MAE | Val/LB drift — fine-tune overfits to val split |
| NAFNet architecture (1.28M params) | Neutral | Too small and different to add real decorrelation |
| SwinIR DF2K pretrained fine-tune | -0.18 MAE | DF2K natural images don't transfer to plant leaves |
| Perceptual loss (VGG-19) | -0.3 MAE | Pulls outputs off the conditional-mean solution MAE rewards |

### What actually moved the score

| Change | MAE improvement |
|---|---|
| Iteration-based schedule (40k iters) + rotation + EMA warmup | -0.040 |
| Multi-seed ensemble of 3 seeds (v2 recipe) | -0.010 |
| Full-data training (no val split) for 2 additional seeds | -0.003 |
| Adding 2 wider RRDB seeds (96 features) to ensemble | **-0.014** |
| Adding a 3rd wider RRDB seed | -0.005 |
| SWA soup (snapshot averaging of 3 wider seeds) | -0.004 |

Wider architecture was the biggest single contributor. Same-architecture seed
ensembling saturated around 15.92.

## Results

LR input (32×32) → SR output (128×128) → HR ground truth (128×128).

![SR Comparison](assets/sr_comparison.png)

## Project structure

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── src/
│   ├── models.py        # RRDBNet generator
│   ├── dataset.py       # Paired SR dataset with augmentations
│   ├── losses.py        # Charbonnier loss
│   ├── utils.py         # EMA, LR schedule, seed helpers
│   ├── train.py         # Training loop (single seed, full data)
│   └── inference.py     # TTA + multi-checkpoint ensemble + submission CSV
├── tests/
│   ├── test_model_output_shape.py
│   └── test_losses.py
├── notebooks/
│   └── kaggle_submission.ipynb   # cGAN version (competition compliance)
└── assets/
    ├── architecture.png
    └── sr_comparison.png
```

## Usage

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Prepare data

Expected directory layout:

```
data/
├── train_Low_Resolution/    # 1,642 32x32 PNG images
├── train_High_Resolution/   # 1,642 128x128 PNG images
├── test_Low_Resolution/     # 495 32x32 PNG images
└── sample_submission.csv
```

### 3. Train

Train a single seed at standard width (64 features):

```bash
python src/train.py \
    --data_dir data/ \
    --save_path checkpoints/rrdb_s42.pt \
    --seed 42 \
    --num_feat 64 \
    --total_iters 25000
```

Train a wider seed (96 features, ~2x params):

```bash
python src/train.py \
    --data_dir data/ \
    --save_path checkpoints/rrdb_wide_s200.pt \
    --seed 200 \
    --num_feat 96 \
    --total_iters 25000
```

Training time on NVIDIA L40S: roughly 45-90 min per seed depending on width.

### 4. Generate ensemble submission

```bash
python src/inference.py \
    --data_dir data/ \
    --checkpoints \
        checkpoints/rrdb_s42.pt \
        checkpoints/rrdb_s43.pt \
        checkpoints/rrdb_s44.pt \
        checkpoints/rrdb_wide_s200.pt \
        checkpoints/rrdb_wide_s201.pt \
        checkpoints/rrdb_wide_s202.pt \
    --output submission.csv
```

`inference.py` auto-detects checkpoint width from the state dict.

### 5. Run tests

```bash
pip install pytest
pytest tests/ -v
```

## Hardware

Trained on **Lightning.ai** (NVIDIA L40S, 48 GB VRAM). A standard-width seed takes
about 45 minutes; a wider seed takes about 75 minutes. Full reproduction
(8 checkpoints + inference) takes roughly 8-10 hours of compute.

Lower-memory GPUs (T4, P100, L4) work but need smaller batch sizes. Training
uses BF16 mixed precision, which requires Ampere (A100/A10) or newer. For older
GPUs, switch to FP16 in `src/train.py`.

## References

- Wang et al., *ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks*
  (ECCV 2018) — RRDBNet architecture.
- Lai et al., *Deep Laplacian Pyramid Networks for Fast and Accurate
  Super-Resolution* (CVPR 2017) — Charbonnier loss.

## License

MIT
