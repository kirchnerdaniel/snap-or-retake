# Snap or Retake – Document Photo Usability

## Overview

This repository contains my solution for the Snap or Retake: Document Photo Usability competition.

The final solution uses ImageNet-pretrained ConvNeXt-Tiny networks to predict document photo usability from grayscale images.

Two submissions were selected for final evaluation:

| Selected submission | Image size | Method | OOF RMSE |
|---|---|---|---:|
| ConvNeXt-Tiny Weighted | 768 × 768 | Family-weighted MSE | 0.118506 |
| ConvNeXt-Tiny Ensemble | 768 × 768 | Equal average of standard and weighted predictions | **0.115528** |

The two component models (standard and family-weighted) were trained using four-fold cross-validation with `group_strict`, mixed precision training (AMP), 12 epochs and seed 42.

The standard component achieved an OOF RMSE of 0.117329. The ensemble reduced this by 0.001801 (1.54%) using fixed 50/50 weights. The private leaderboard score is not yet known.

The complete experiment history is available in [EXPERIMENTS.md](EXPERIMENTS.md).

## 1. Environment setup

Clone the repository and configure the Docker environment.

```bash
cp .env.example .env
docker compose build
docker compose run --rm lab python scripts/check_env.py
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
docker compose run --rm lab python -m src.prepare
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

Run the following commands from the repository root after preparing the dataset and extracting both checkpoint archives. Each component submission averages the predictions of its four fold models.

### Generate the standard component

```bash
mkdir -p models/convnext_tiny_768/submissions
mkdir -p models/convnext_tiny_768_weighted/submissions
mkdir -p submissions

docker compose run --rm lab python -m src.predict \
    models/convnext_tiny_768/convnext_tiny_768_fold0_seed42.pt \
    models/convnext_tiny_768/convnext_tiny_768_fold1_seed42.pt \
    models/convnext_tiny_768/convnext_tiny_768_fold2_seed42.pt \
    models/convnext_tiny_768/convnext_tiny_768_fold3_seed42.pt \
    --out models/convnext_tiny_768/submissions/convnext_tiny_768.csv
```

### Submission 1 – Family-weighted ConvNeXt-Tiny 768

```bash
docker compose run --rm lab python -m src.predict \
    models/convnext_tiny_768_weighted/convnext_tiny_768_fold0_seed42.pt \
    models/convnext_tiny_768_weighted/convnext_tiny_768_fold1_seed42.pt \
    models/convnext_tiny_768_weighted/convnext_tiny_768_fold2_seed42.pt \
    models/convnext_tiny_768_weighted/convnext_tiny_768_fold3_seed42.pt \
    --out models/convnext_tiny_768_weighted/submissions/convnext_tiny_768_weighted.csv

docker compose run --rm lab python scripts/check_submission.py \
    models/convnext_tiny_768_weighted/submissions/convnext_tiny_768_weighted.csv
```

### Submission 2 – Equal-weight ensemble

The ensemble averages the two component probabilities for each `image_id`, with fixed weights of 0.5 and 0.5. No additional checkpoint or model training is required.

The `scripts/ensemble.py` script also evaluates OOF RMSE before creating the test submission. It therefore requires the four `*_val.csv` files in each component model directory in addition to the two test prediction CSVs generated above. If the validation CSVs are not included in the downloaded archives, obtain them from the original training outputs or regenerate them by running the four training folds for each component using its original configuration and seed 42 (see Section 5).

```bash
docker compose run --rm lab python -m scripts.ensemble
docker compose run --rm lab python scripts/check_submission.py \
    submissions/convnext_tiny_768_ensemble.csv
```

Expected OOF output from the original validation CSVs:

```text
Evaluated photographs: 1794
Base RMSE:     0.117329
Weighted RMSE: 0.118506
Ensemble RMSE: 0.115528
Improvement:   0.001801
```

The selected submission files are:

- `models/convnext_tiny_768_weighted/submissions/convnext_tiny_768_weighted.csv`
- `submissions/convnext_tiny_768_ensemble.csv`

Both contain 1,628 test predictions.

## 5. Reproducing training

The original component configurations are `configs/convnext_tiny_768.yaml` and `configs/convnext_tiny_768_weighted.yaml`. To retrain, run the following for each fold (GPU recommended). Existing checkpoints in these directories will be overwritten, so preserve the original archives before retraining.

```bash
for model in convnext_tiny_768 convnext_tiny_768_weighted; do
    for fold in 0 1 2 3; do
        docker compose run --rm lab python -m src.train \
            --fold "$fold" --seed 42 --config "configs/$model.yaml" \
            --out "models/$model"
    done
    docker compose run --rm lab python scripts/oof.py "models/$model"
done
```

The original training used Kaggle Tesla T4 GPUs with AMP. Exact numerical reproduction on different hardware or software versions is not guaranteed. The original checkpoints and validation CSVs are preferred for reproducing the submitted results.
