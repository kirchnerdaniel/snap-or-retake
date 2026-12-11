# Experiment log

## Experiment results

All models were evaluated using the four `group_strict` folds. Out-of-fold RMSE was calculated using the pooled validation predictions with `eval_ok = 1`.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | The reference | Baseline model | `configs/reference.yaml` | 0.1853 | 0.1879 | 0.2331 | 0.1794 | 0.1993 | yes |
| 1 | Pretrained ResNet18 | Transfer learning improves feature extraction | `configs/resnet18.yaml` | 0.1356 | 0.1276 | 0.1700 | 0.1411 | 0.1469 | yes |
| 2 | ConvNeXt-Tiny | A stronger pretrained backbone improves feature extraction | `configs/convnext_tiny_512.yaml` | 0.1331 | 0.1327 | 0.1347 | 0.1280 | 0.1319 | yes |
| 3 | Increase image resolution to 768 | Higher resolution preserves fine details and blur information | `configs/convnext_tiny_768.yaml` | 0.1226 | 0.1171 | 0.1204 | 0.1107 | 0.1173 | yes |
| 4 | Family-weighted MSE | Improve prediction accuracy for difficult document categories | `configs/convnext_tiny_768_weighted.yaml` | 0.1248 | 0.1180 | 0.1181 | 0.1147 | 0.118506 | no (standalone OOF); used in ensemble |
| 5 | Multi-scale feature pooling | Combine low-level details with high-level features | `configs/convnext_tiny_768_multiscale.yaml` | 0.1229 | 0.1187 | — | 0.1167 | 0.1252 | no |
| 6 | Normalized residual multi-scale head | Preserve the original prediction branch while learning a multi-scale correction | `configs/convnext_tiny_768_residual.yaml` | 0.1189 | 0.1278 | 0.1209 | 0.1157 | 0.1202 | no |
| 7 | Dropout 0.3 and 20 epochs | Improve regularization while allowing longer training | `configs/convnext_tiny_768_dropout.yaml` | 0.1298 | 0.1151 | 0.1263 | 0.1085 | 0.1197 | no |
| 8 | Increase resolution to 1024 and reduce batch size | Preserve finer image details within GPU memory limits | `configs/convnext_tiny_1024.yaml` | 0.1318 | 0.1285 | 0.1429 | 0.1252 | 0.1326 | no |
| 9 | Equal-weight ensemble of steps 3 and 4 | Average predictions to reduce complementary errors | `scripts/ensemble.py` | — | — | — | — | **0.115528** | yes |

A dash indicates that the individual fold result was not available in the recorded results used for this log. The ensemble OOF score was measured directly on 1,794 eligible validation photographs. The `kept?` column refers to the improving OOF chain; the weighted model was also retained for the final Kaggle selection and as an ensemble component.

## Family-weighted loss

Residual analysis identified sparse and table documents as the most challenging categories. A weighted MSE loss was introduced with the following family-specific weights:

| Family | Weight | Original RMSE | Weighted RMSE |
|---|---:|---:|---:|
| Prose | 1.12 | 0.109 | 0.102 |
| Receipt | 1.00 | 0.101 | 0.106 |
| Sparse | 1.51 | 0.133 | 0.135 |
| Table | 1.46 | 0.130 | 0.131 |
| Twocol | 1.11 | 0.108 | 0.112 |

The weights were selected heuristically based on the previous residual analysis. All other training parameters remained unchanged.

The weighted model did not improve the overall OOF RMSE. However, it achieved a better position on the public Kaggle leaderboard.

## Additional experiments

- **Multi-scale pooling:** mean and max pooling from four ConvNeXt stages, followed by a 128-unit hidden layer. This increased access to intermediate features but did not improve OOF RMSE (0.1252).
- **Residual multi-scale:** stage-wise LayerNorm, a 64-unit correction head, and an additive correction to the original logit. The full network was trained from ImageNet-pretrained backbone weights, rather than from the previous task-specific checkpoints. OOF RMSE was 0.1202.
- **Dropout and longer training:** dropout was increased from 0.1 to 0.3 and training was extended from 12 to 20 epochs. OOF RMSE was 0.1197. Because both settings changed, their individual effects cannot be isolated.
- **Resolution 1024:** the initial run failed with a CUDA out-of-memory error. The batch size was reduced from 16 to 8 to complete training. OOF RMSE was 0.1326. The resolution and batch-size effects cannot be isolated.

## Equal-weight ensemble

The original ConvNeXt-Tiny 768 and family-weighted ConvNeXt-Tiny 768 predictions were averaged with fixed, equal weights (0.5 each). The weights were specified before measuring the ensemble OOF score and were not fitted to the validation targets.

For OOF evaluation, the four validation CSV files from each model were pooled and aligned by `image_id`. The script verified matching image identifiers, targets and `eval_ok` flags. RMSE was computed on the 1,794 photographs with `eval_ok = 1`, after averaging the predictions (not the RMSE values).

| Method | OOF RMSE |
|---|---:|
| Original ConvNeXt-Tiny 768 | 0.117329 |
| Family-weighted ConvNeXt-Tiny 768 | 0.118506 |
| Equal-weight ensemble | **0.115528** |

The ensemble reduced OOF RMSE by 0.001801 (approximately 1.54%) compared with the previous best model. No additional training or GPU inference was required. The same 50/50 averaging rule was applied to the two existing test submission CSV files, aligned by `image_id`.

Reproduce the ensemble from the repository root with:

```bash
python -m scripts.ensemble
python scripts/check_submission.py submissions/convnext_tiny_768_ensemble.csv
```

The script uses the four validation CSV files in each component model directory and the two existing test submission CSV files in their respective `submissions/` subdirectories.

## Conclusion

The best standalone model based on OOF RMSE is ConvNeXt-Tiny at 768 × 768 pixels. The best overall OOF result is the equal-weight ensemble, at 0.115528.

The four improving steps are:

| Improvement | Experiment | OOF RMSE |
|---|---|---:|
| Baseline | Reference (0) | 0.1993 |
| 1 | Pretrained ResNet18 (1) | 0.1469 |
| 2 | ConvNeXt-Tiny 512 (2) | 0.1319 |
| 3 | ConvNeXt-Tiny 768 (3) | 0.117329 |
| 4 | Equal-weight ensemble (9) | **0.115528** |

The unsuccessful experiments were retained in the log for transparency. The family-weighted model did not improve standalone OOF RMSE, but contributed to the successful ensemble and achieved the best public leaderboard result among the final selected submissions.

## Selected submissions

### Submission 1 – Family-weighted ConvNeXt-Tiny 768

- File: `convnext_tiny_768_weighted.csv`
- OOF RMSE: 0.118506
- Public RMSE: 0.13549
- Public leaderboard position at original submission: 46
- Checkpoints: `models/convnext_tiny_768_weighted/`

### Submission 2 – Equal-weight ensemble (fourth improvement)

- File: `submissions/convnext_tiny_768_ensemble.csv`
- OOF RMSE: 0.115528
- Public leaderboard result: better than the original 768 model, slightly worse than the family-weighted model
- Ensemble script: `scripts/ensemble.py`
- Component checkpoints: `models/convnext_tiny_768/` and `models/convnext_tiny_768_weighted/`
- Component weights: 0.5 and 0.5

Both submissions were selected for final evaluation. The private leaderboard RMSE is not yet known; the private score requirement cannot be confirmed until final evaluation.
