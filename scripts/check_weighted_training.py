import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data import Photos, train_table, cache_path, TARGET
from src.loss import loss_fn

cfg = load_config("configs/convnext_tiny_768_weighted.yaml")
df = train_table(cfg)

family_weights = cfg["train"]["family_weights"]

rows = df.groupby("family").head(1)
weights = rows["family"].map(family_weights)

assert weights.notna().all()

ds = Photos(
    [cache_path(cfg, "train", i) for i in rows["image_id"]],
    rows[TARGET],
    size=cfg["data"]["image_size"],
    weights=weights
)

dl = DataLoader(ds, batch_size=len(ds))

x, y, w = next(iter(dl))

print("Image shape:", x.shape)

for family, weight in zip(rows["family"], w):
    print(f"{family}: {weight.item():.2f}")

assert torch.allclose(
    w, torch.tensor(weights.to_numpy(), dtype=torch.float32)
)

out = torch.zeros_like(y, requires_grad=True)
loss = loss_fn(out, y, weights=w)

loss.backward()

assert torch.isfinite(loss)
assert torch.isfinite(out.grad).all()

print("PASS: weighted data loading and backward pass")