"""Why the GradScaler, on your own network (lecture 3, part 3): lab 7, after TASK 1. Given.

    python scripts/amp_gradients.py        # about 10 seconds; the picture: models/amp_gradients.png

One batch of 16 training photographs goes through ResNet-18 at the first step
of fine-tuning, all in float32. The script keeps the gradient that flows back
into every convolution's output: in 16 bits, these numbers would have to fit
into float16, whose smallest number is about 6e-8. It counts how many would
become 0, as they are and multiplied by 65536, the GradScaler's starting scale.
"""
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import torch  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from src.config import load_config
from src.data import Photos, cache_path, train_table
from src.loss import loss_fn
from src.model import PretrainedCNN

cfg = load_config("configs/resnet18.yaml")
rows = train_table(cfg).sample(16, random_state=0)
photos = Photos([cache_path(cfg, "train", i) for i in rows["image_id"]], rows["usability"], size=512)
x, y = torch.stack([photos[i][0] for i in range(16)]), torch.stack([photos[i][1] for i in range(16)])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = PretrainedCNN("resnet18", pretrained=True).to(dev).train()

grads = []
def keep(module, inputs, output):                                 # every 97th value: plenty for a histogram
    output.register_hook(lambda g: grads.append(g.detach().abs().flatten()[::97].float().cpu()))
hooks = [m.register_forward_hook(keep) for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
loss_fn(net(x.to(dev)), y.to(dev)).backward()
for h in hooks:
    h.remove()
g = torch.cat(grads).numpy()
g = g[g > 0]

SMALLEST, SCALE = 2.0 ** -24, 2.0 ** 16                           # float16's smallest number; the GradScaler's start
zero, zero_scaled = (g < SMALLEST / 2).mean(), (g * SCALE < SMALLEST / 2).mean()
print(f"in float16, {zero:.0%} of these gradients would be 0; multiplied by {SCALE:.0f} first, {zero_scaled:.2%}")

fig, ax = plt.subplots(figsize=(7.2, 3.0))
edges = np.arange(-14, 6.01, 0.25)
share = np.full(len(g), 100 / len(g))
ax.hist(np.log10(g), bins=edges, weights=share, color="#2a78d6", alpha=0.85,
        label=f"the gradients: {zero:.0%} would be 0 in float16")
ax.hist(np.log10(g * SCALE), bins=edges, weights=share, color="#eb6834", alpha=0.7,
        label=f"× {SCALE:.0f}, the GradScaler: {zero_scaled:.2%} would be 0")
ax.axvspan(-14, np.log10(SMALLEST), color="#a8a79f", alpha=0.25, lw=0)
ax.axvline(np.log10(SMALLEST), color="#52514e", lw=1)
ax.axvline(np.log10(65504), color="#52514e", lw=1, ls=":")
top = ax.get_ylim()[1]
ax.text(-13.8, top * 0.95, "float16 rounds\nthese to 0", ha="left", va="top", fontsize=9, color="#52514e")
ax.text(np.log10(65504) - 0.2, top * 0.95, "float16's\nlargest", ha="right", va="top", fontsize=9, color="#52514e")
ax.set_xlim(-14, 6)
ax.set_xlabel("log₁₀ |gradient|")
ax.set_ylabel("% of the values")
ax.set_title("Gradients flowing back through ResNet-18, one batch, first step", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("models/amp_gradients.png", dpi=120)
print("the picture: models/amp_gradients.png")