from pathlib import Path

import numpy as np
import pandas as pd

from src.data import TARGET


def load_oof(directory):
    files = sorted(Path(directory).glob("*_val.csv"))

    assert len(files) == 4, f"Expected 4 folds: {directory}"

    df = pd.concat(
        [pd.read_csv(file) for file in files],
        ignore_index=True
    )

    assert df["image_id"].is_unique

    return df.sort_values("image_id").reset_index(drop=True)


base = load_oof("models/convnext_tiny_768")
weighted = load_oof("models/convnext_tiny_768_weighted")

assert base["image_id"].equals(weighted["image_id"])
assert base[TARGET].equals(weighted[TARGET])
assert base["eval_ok"].equals(weighted["eval_ok"])

ensemble = base.copy()

ensemble["pred"] = (
    0.5 * base["pred"] +
    0.5 * weighted["pred"]
)

mask = ensemble["eval_ok"] == 1


def rmse(df):
    return np.sqrt(
        np.mean(
            (df.loc[mask, TARGET] - df.loc[mask, "pred"]) ** 2
        )
    )


print(f"Evaluated photographs: {mask.sum()}")
print(f"Base RMSE:     {rmse(base):.6f}")
print(f"Weighted RMSE: {rmse(weighted):.6f}")
print(f"Ensemble RMSE: {rmse(ensemble):.6f}")

print(f"Improvement:   {rmse(base) - rmse(ensemble):.6f}")

# Create ensemble submission

sub_base = pd.read_csv(
    "models/convnext_tiny_768/submissions/convnext_tiny_768.csv"
)

sub_weighted = pd.read_csv(
    "models/convnext_tiny_768_weighted/submissions/convnext_tiny_768_weighted.csv"
)

sub_base = sub_base.sort_values("image_id").reset_index(drop=True)
sub_weighted = sub_weighted.sort_values("image_id").reset_index(drop=True)

assert sub_base["image_id"].is_unique
assert sub_weighted["image_id"].is_unique
assert sub_base["image_id"].equals(sub_weighted["image_id"])
assert list(sub_base.columns) == list(sub_weighted.columns)
assert len(sub_base) == 1628

submission = sub_base.copy()

submission[TARGET] = (
    0.5 * sub_base[TARGET] +
    0.5 * sub_weighted[TARGET]
)

assert submission[TARGET].between(0, 1).all()

Path("submissions").mkdir(exist_ok=True)

submission.to_csv(
    "submissions/convnext_tiny_768_ensemble.csv",
    index=False
)

print("Ensemble submission saved.")