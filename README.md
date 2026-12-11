# Snap or Retake – Document Photo Usability

## Overview

This repository contains my solution for the Snap or Retake: Document Photo Usability competition.

The final solution uses ImageNet-pretrained ConvNeXt-Tiny networks to predict document photo usability from grayscale images.

Two submissions were selected for final evaluation:

| Model | Image size | Loss | OOF RMSE |
|---|---|---|---|
| ConvNeXt-Tiny | 768 × 768 | MSE | 0.1173 |
| ConvNeXt-Tiny Weighted | 768 × 768 | Family-weighted MSE | 0.1185 |

Both models were trained using four-fold cross-validation with `group_strict`, mixed precision training (AMP), 12 epochs and seed 42.

The complete experiment history is available in [EXPERIMENTS.md](EXPERIMENTS.md).

## 1. Environment setup

Clone the repository and configure the Docker environment.

```bash
cp .env.example .env
docker compose build
docker compose run --rm dev python scripts/check_env.py
```

For GPU support, enable the appropriate `COMPOSE_FILE` setting in `.env`.

Weights & Biases logging can be disabled by setting:

```text
WANDB_MODE=disabled
```

## 2. Dataset

Download the training dataset and the competition test dataset.

Place the files in the following structure:

```text
data/raw/
    train.csv
    train/
    test/
    sample_submission.csv
```

The training dataset contains 1841 photographs, and the test dataset contains 1628 photographs.

Prepare the images:

```bash
docker compose run --rm dev python -m src.prepare
```

The dataset is not included in this repository.

## 3. Trained checkpoints

The trained checkpoints are hosted externally because of their file sizes.

### ConvNeXt-Tiny 768

- Archive: `convnext_768_checkpoints.tar.gz`
- Download: https://drive.google.com/file/d/1zKzAKjCi-frVSc-4d_Ia6j1Am_e8acqM/view?usp=drive_link
- Size: 412818354 bytes
- SHA-256:

```text
7c4f7684a7d088e67224e08c6224b9cecb5c9a00286ebbcbd4eacec903a5958c
```

### ConvNeXt-Tiny 768 Weighted

- Archive: `convnext_768_weighted_checkpoints.tar.gz`
- Download: https://drive.google.com/file/d/16XxZ7IzaMlEZGtouvUKaVkZYY_cAXC2B/view?usp=drive_link
- Size: 412818049 bytes
- SHA-256:

```text
1020b8ed216e176a62b12d7bf3334b6271ca398c54512eead10d10d8359d0c99
```

Download both archives into the repository root.

Verify their integrity:

```bash
sha256sum convnext_768_checkpoints.tar.gz
sha256sum convnext_768_weighted_checkpoints.tar.gz
```

Extract the archives:

```bash
tar -xzf convnext_768_checkpoints.tar.gz
tar -xzf convnext_768_weighted_checkpoints.tar.gz
```

Each archive contains four trained checkpoints, one for each validation fold.

## 4. Reproducing the selected submissions

The predictions of the four fold models are averaged to generate each submission.

### Submission 1 – ConvNeXt-Tiny 768

```bash
docker compose run --rm dev python -m src.predict \
    models/convnext_tiny_768/convnext_tiny_768_fold0_seed42.pt \
    models/convnext_tiny_768/convnext_tiny_768_fold1_seed42.pt \
    models/convnext_tiny_768/convnext_tiny_768_fold2_seed42.pt \
   