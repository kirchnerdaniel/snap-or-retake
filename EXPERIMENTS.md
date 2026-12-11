# Experiment log

## Experiment results

All models were evaluated using the four `group_strict` folds. Out-of-fold RMSE was calculated using the pooled validation predictions with `eval_ok = 1`.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | The reference | Baseline model | `configs/reference.yaml` | 0.1853 | 0.1879 | 0.2331 | 0.1794 | 0.1993 | yes |
| 1 | Pretrained ResNet18 | Transfer learning improves feature extraction | `configs/resnet18.yaml` | 0.1356 | 0.1276 | 0.1700 | 0.1411 | 0.1469 | yes |
| 2 | ConvNeXt-Tiny | A stronger pretrained backbone improves feature extraction | `configs/convnext_tiny_512.yaml` | 0.1331 | 0.1327 | 0.1347 | 0.1280 | 0.1319 | yes |
| 3 | Increase image resolution to 768 | Higher resolution preserves fine details and blur information | `configs/convnext_tiny_768.yaml` | 0.1226 | 0.1171 | 0.1204 | 0.1107 | 0.1173 | yes |
| 4 | Family-weighted MSE | Improve prediction accuracy for difficult document categories | `configs/convnext_tiny_768_weighted.yaml` | 0.1248 | 0.1180 | 0.1181 | 0.1147 | 0.1185 | no |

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

## Conclusion

The best model based on OOF RMSE is ConvNeXt-Tiny with a resolution of 768 × 768 pixels.

The weighted model achieved a slightly higher OOF RMSE but performed better on the public leaderboard.

## Selected submissions

### Submission 1 – Step 3

- File: `submissions/convnext_tiny_768.csv`
- OOF RMSE: 0.1173
- Public RMSE: 0.13846
- Public leaderboard position at submission: 53
- Checkpoints: `models/convnext_tiny_768/`

### Submission 2 – Step 4

- File: `submissions/convnext_tiny_768_weighted.csv`
- OOF RMSE: 0.1185
- Public RMSE: 0.13549
- Public leaderboard position at submission: 46
- Checkpoints: `models/convnext_tiny_768_weighted/`

Both submissions are above the signature line and were selected for final evaluation.