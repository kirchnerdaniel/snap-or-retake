import torch
from src.loss import loss_fn

out = torch.logit(torch.tensor([0.7, 0.5, 0.7]))
y = torch.tensor([0.8, 0.8, 0.5])
weights = torch.tensor([1.0, 1.51, 1.46])

normal = loss_fn(out, y)
weighted = loss_fn(out, y, weights=weights)
equal = loss_fn(out, y, weights=torch.ones_like(y))

print("Normal MSE:", normal.item())
print("Weighted MSE:", weighted.item())
print("Equal weights MSE:", equal.item())

assert torch.isclose(normal, equal)
assert torch.isclose(weighted, torch.tensor(0.2043 / 3.97))

print("PASS: weighted loss works correctly")