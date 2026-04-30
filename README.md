# Adversarial Range-Doppler Augmentation (ARDA)
### Cross-Subject Gesture Recognition with Soli Dataset

> Karan Singh Samyal (2025EEY7628) · Aayush Rana (2025EEY7634)

---

## Overview

ARDA is a unified adversarial framework for hand-gesture recognition from Project Soli millimeter-wave radar. It tackles two core challenges simultaneously:

1. **Fine-grained class confusion** — gestures like `pinch_index`, `pinch_pinky`, `finger_slide`, and `finger_rub` produce nearly identical range-Doppler (RD) signatures.
2. **Cross-subject generalization** — radar responses vary significantly across subjects, causing models to overfit to training-set identities.

The solution combines three adversarial components sharing a single `FrameCNN + BiGRU` encoder:

| Component | Purpose | Gain |
|-----------|---------|------|
| **Focal Loss** | Handles class imbalance | Overall ↑ 47.6% → 71.4% |
| **DANN (GRL)** | Subject-invariant features | Overall ↑ 47.6% → 73.1% (+25.5pp) |
| **cWGAN-GP** | Augments fine-grained classes | Fine-class ↑ 67.6% → 87.0% (+19.4pp) |

---

## Requirements

```bash
pip install torch torchvision h5py numpy
```

- Python 3.8+
- PyTorch 1.12+
- CUDA-capable GPU recommended (falls back to CPU automatically)

---

## Dataset

Place the Soli `.h5` dataset files under:

```
SoliData/dsp/
  ├── 0_0_0.h5
  ├── 0_0_1.h5
  └── ...
```

Each filename follows the pattern `{gesture_id}_{subject_id}_{instance_id}.h5`.  
The dataset contains **16 subjects**, **12 gesture classes** (11 gestures + no-gesture), and 4-channel 32×32 range-Doppler maps per frame.

---

## Running the Training

### Single fold

```bash
# Train and evaluate on fold 0 (subjects 0–7 train, 8–15 test)
python arda.py --fold 0

# Train and evaluate on fold 1 (subjects 8–15 train, 0–7 test)
python arda.py --fold 1
```

### Both folds (full cross-subject evaluation)

```bash
python arda.py --fold both
```

---

## Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--root` | `SoliData/dsp` | Path to the directory containing `.h5` files |
| `--fold` | `both` | Which fold(s) to run: `0`, `1`, or `both` |
| `--epochs` | `20` | Number of Phase 2 (classifier) training epochs |
| `--gan_epochs` | `10` | Number of Phase 1 (GAN) training epochs |
| `--batch` | `16` | Batch size for the main classifier |
| `--gan_batch` | `64` | Batch size for GAN training |
| `--T` | `40` | Number of frames per sequence |
| `--n_synth` | `8` | Synthetic samples added per real batch |
| `--workers` | `2` | DataLoader worker processes |
| `--device` | `cuda` | Device to use (`cuda` or `cpu`) |
| `--seed` | `0` | Random seed for reproducibility |
| `--lam_dann` | `1.0` | Maximum DANN gradient-reversal weight λ |
| `--warmup` | `5` | Warmup epochs before DANN and GAN augmentation activate |
| `--limit` | `0` | Cap on training files (0 = no limit) |
| `--test_limit` | `0` | Cap on test files (0 = no limit) |
| `--name` | `full` | Experiment name tag (for logging) |
| `--no_dann` | flag | Disable the subject-adversarial branch |
| `--no_gan` | flag | Disable the cWGAN-GP augmentation |
| `--no_focal` | flag | Use standard cross-entropy instead of focal loss |

### Example: ablation runs

```bash
# Baseline (no adversarial components)
python arda.py --fold both --no_dann --no_gan --no_focal

# Focal loss only
python arda.py --fold both --no_dann --no_gan

# DANN only
python arda.py --fold both --no_gan

# GAN augmentation only
python arda.py --fold both --no_dann

# Full model (default)
python arda.py --fold both
```

---

## Training Protocol

Training runs in two sequential phases:

**Phase 1 — cWGAN-GP (fine-grained frame synthesis)**
- Trains a class-conditional Wasserstein GAN with gradient penalty on individual RD frames from the four fine-grained gesture classes.
- Uses only training-fold subjects to avoid data leakage.

**Phase 2 — Joint encoder/classifier/discriminator training**
- First `--warmup` epochs: classifier trains alone (λ = 0, no synthetic data).
- Remaining epochs: DANN gradient reversal and GAN-synthesized sequences are progressively introduced using a sigmoidal λ schedule.

---

## Model Architecture

```
Input: X ∈ ℝ^{T × 4 × 32 × 32}
         │
    FrameCNN (per-frame VGG-style 2D CNN)
         │
    BiGRU → mean pool
         │
    128-d embedding z
    ┌────┴────┬──────────────┐
    │         │              │
Classifier  SubDisc       (GAN phase)
(12-class   (via GRL,    cWGAN-GP
focal loss) DANN loss)   synthesizes
                         fine frames
```

---

## Results Summary

Two-fold cross-subject evaluation on the Soli dataset:

| Configuration | Overall Mean | Fine-Class Mean |
|---------------|-------------|-----------------|
| Baseline | 64.3% | 73.5% |
| + Focal | 73.7% | 75.8% |
| + DANN | 71.5% | 66.5% |
| **+ GAN** | **75.5%** | **84.1%** |
| Full (all) | 62.9% | 71.9% |

"Fine" classes: `pinch_index` (0), `finger_slide` (2), `pinch_pinky` (3), `finger_rub` (7).

---

## References

1. Wang et al. — *Interacting with Soli*, UIST 2016
2. Ganin & Lempitsky — *Unsupervised domain adaptation by backpropagation*, ICML 2015
3. Ganin et al. — *Domain-adversarial training of neural networks*, JMLR 2016
4. Gulrajani et al. — *Improved training of Wasserstein GANs*, NeurIPS 2017
5. Arjovsky et al. — *Wasserstein GANs*, ICML 2017
6. Lin et al. — *Focal loss for dense object detection*, ICCV 2017

