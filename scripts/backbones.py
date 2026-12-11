"""What a backbone buys and what it costs (lecture 6, parts 3 to 5; lecture 3): lab 7, TASK 2.

    python scripts/backbones.py --check    # TASK 2's check: seconds (TODO 4, 5 on a GPU only)
    python scripts/backbones.py facts      # TASK 2a: what it buys
    python scripts/backbones.py cost       # TASK 2b: what it buys, costs, and where the memory is (a GPU;
                                           #   about a minute); the picture: models/backbones.png

1. What it buys: parameters, multiply-adds and ImageNet accuracy, from the
   description torchvision keeps with the ImageNet weights (nothing downloaded).
2. What it costs: seconds per training step and peak GPU memory, measured on
   your GPU at 512 px, batch 16, in 16 bits (your src/amp.py) and in float32.
3. Where the memory is: per parameter, the weights, gradients and Adam's two
   moments; per photograph, every layer's output, kept for the backward pass.
   Lecture 3's estimate, batch x values x bytes, next to the measured peak.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torchvision import models

from src.amp import autocast, backward_and_step, grad_scaler
from src.loss import loss_fn
from src.model import PretrainedCNN

CANDIDATES = ["resnet18", "efficientnet_b0", "convnext_tiny"]
STEPS_4_FOLDS = 4 * 12 * 86            # four folds of 12 epochs, about 1380 training photographs / batch 16


def backbone_facts(name: str) -> dict:
    """Parameters (millions), GFLOPS for one 224 px image, ImageNet top-1 (%): torchvision's description."""
    w = models.get_model_weights(name).DEFAULT        # the ImageNet weights' description, nothing downloaded
    return {
        "parameters (M)": w.meta["num_params"] / 1e6,
        "GFLOPS at 224 px": w.meta["_ops"],
        "ImageNet top-1 (%)": w.meta["_metrics"]["ImageNet-1K"]["acc@1"]
    }               # TODO 3: the accuracy on ImageNet-1K


def step_cost(name: str, size: int = 512, amp=True, batch: int = 16, steps: int = 10) -> dict:
    """Seconds per training step and peak GPU memory (GB) of one backbone, on random data."""
    dev = torch.device("cuda")
    model = PretrainedCNN(name, pretrained=False).to(dev)       # random weights: the same cost, no download
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = grad_scaler(dev, amp)
    x = torch.rand(batch, 1, size, size, device=dev)
    y = torch.rand(batch, device=dev)                                    # TODO 4: ... and of labels, on the GPU
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        for i in range(3 + steps):
            if i == 3:                                           # the first 3 steps warm up, untimed
                torch.cuda.synchronize(dev)                      # wait until the GPU has finished: CUDA is asynchronous
                t0 = time.perf_counter()
            with autocast(dev, amp):
                out = model(x)
            backward_and_step(loss_fn(out, y), model, opt, scaler)      # TODO 5: one training step, as src/train.py does it
        torch.cuda.synchronize(dev)
        return {"s per step": (time.perf_counter() - t0) / steps,
                "peak GB": torch.cuda.max_memory_allocated(dev) / 1e9}
    except torch.OutOfMemoryError:
        return {"s per step": float("nan"), "peak GB": float("inf")}   # does not fit on this GPU
    finally:
        del model, opt
        torch.cuda.empty_cache()


def kept_values(name: str, size: int = 512) -> tuple[int, int]:
    """(values every layer outputs for one photograph, parameters): what training keeps, per photograph and per
    parameter. A forward hook on every layer counts its output."""
    net, total = getattr(models, name)().train(), 0

    def count(module, inputs, output):
        nonlocal total
        total += output[0].numel() if isinstance(output, torch.Tensor) and output.dim() == 4 else 0

    hooks = [m.register_forward_hook(count) for m in net.modules() if not list(m.children())]
    with torch.no_grad():
        net(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    return total, sum(p.numel() for p in net.parameters())


def picture(facts: pd.DataFrame, cost: pd.DataFrame | None, memory: pd.DataFrame, path: str) -> None:
    """The three tables as bar panels, one row per backbone."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [(facts, "parameters (M)", None), (facts, "GFLOPS at 224 px", None), (facts, "ImageNet top-1 (%)", None),
              (memory, "layer outputs per photograph (M values)", None)]
    if cost is not None:
        panels += [(cost, "s per step", ("16-bit", "float32")), (cost, "peak GB", ("16-bit", "float32"))]
    rows = (len(panels) + 2) // 3
    fig, grid = plt.subplots(rows, 3, figsize=(11, 2.7 * rows), squeeze=False)
    axes = list(grid.flat)
    for ax in axes[len(panels):]:
        ax.axis("off")
    names = list(facts.index)
    y = range(len(names))[::-1]
    for ax, (table, title, pair) in zip(axes, panels):
        if pair is None:
            values = table[title].astype(float)
            ax.barh(list(y), values, color="#2a78d6", height=0.6)
            for yi, v in zip(y, values):
                ax.text(v, yi, f" {v:.3g}", va="center", fontsize=8.5)
        else:
            for k, (part, colour) in enumerate(zip(pair, ("#2a78d6", "#eb6834"))):
                values = table[f"{title}, {part}"].astype(float).replace(float("inf"), float("nan"))
                yy = [v + 0.2 - 0.4 * k for v in y]
                ax.barh(yy, values, color=colour, height=0.38, label=part)
                for yi, v in zip(yy, values):
                    if v == v:
                        ax.text(v, yi, f" {v:.3g}", va="center", fontsize=8)
            if title == "peak GB":
                ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax.set_yticks(list(y), names if axes.index(ax) % 3 == 0 else [""] * len(names))
        ax.set_title(title.replace(" per photograph (M values)", ", M per photo"), loc="left", fontsize=9.5,
                     fontweight="bold")
        ax.margins(x=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"\nthe picture: {path}")


def check() -> bool:
    ok = True

    def report(passed: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + what)

    try:
        f = backbone_facts("resnet18")
        report(abs(f["parameters (M)"] - 11.69) < 0.01, f"TODO 1: ResNet-18 has 11.69 M parameters ({f['parameters (M)']})")
        report(abs(f["GFLOPS at 224 px"] - 1.81) < 0.01, f"TODO 2: ResNet-18, 1.81 GFLOPS ({f['GFLOPS at 224 px']})")
        report(abs(f["ImageNet top-1 (%)"] - 69.76) < 0.01, f"TODO 3: ResNet-18, 69.76 % ({f['ImageNet top-1 (%)']})")
    except Exception as e:                                         # an unsolved TODO lands here
        report(False, f"TODO 1, 2, 3: backbone_facts is not complete ({type(e).__name__}: {e})")
    for name in CANDIDATES[1:]:
        try:
            PretrainedCNN(name, pretrained=False)
            report(True, f"src/model.py knows {name} (README, step 2)")
        except Exception as e:
            report(False, f"src/model.py does not know {name}: README, step 2 ({type(e).__name__}: {e})")
    if torch.cuda.is_available():
        try:
            c = step_cost("resnet18", size=128, batch=4, steps=2)
            # a real step leaves gradients and Adam's two moments: 4 float32 numbers per parameter, 187 MB
            need = 4 * 4 * sum(p.numel() for p in PretrainedCNN("resnet18", pretrained=False).parameters()) / 1e9
            report(c["s per step"] > 0 and c["peak GB"] >= need,
                   f"TODO 4, 5: step_cost trains: peak {c['peak GB']:.3f} GB, at least {need:.3f} GB "
                   "(weights, gradients, Adam's two moments)")
        except Exception as e:
            report(False, f"step_cost: {type(e).__name__}: {e}")
    else:
        print("----  TODO 4, 5: step_cost needs a GPU; on this machine it is not checked (Kaggle: README, Kaggle)")
    return ok


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "--check":
        sys.exit(0 if check() else 1)
    if what not in ("facts", "cost"):
        sys.exit("usage: python scripts/backbones.py facts | cost | --check")
    pd.set_option("display.width", 140)
    facts = pd.DataFrame({n: backbone_facts(n) for n in CANDIDATES}).T
    print("1. What it buys (torchvision's description of the ImageNet weights)\n", facts.round(2), "\n")
    if what == "facts":                      # TASK 2a: stop here; stop 1 is about what "cost" measures
        return

    cost = None
    if torch.cuda.is_available():
        rows = {}
        for n in CANDIDATES:
            half, full = step_cost(n, 512, True), step_cost(n, 512, False)
            rows[n] = {"s per step, 16-bit": half["s per step"], "s per step, float32": full["s per step"],
                       "peak GB, 16-bit": half["peak GB"], "peak GB, float32": full["peak GB"],
                       "4 folds, GPU minutes, 16-bit": half["s per step"] * STEPS_4_FOLDS / 60}
        cost = pd.DataFrame(rows).T
        print(f"2. What it costs on {torch.cuda.get_device_name(0)}: 512 px, batch 16\n", cost.round(3), "\n")
    else:
        print("2. What it costs: needs a GPU (here none). Run this script on Kaggle (README, Kaggle).\n")

    memory = {}
    for n in CANDIDATES:
        values, params = kept_values(n)
        memory[n] = {"weights, gradients, Adam (MB)": 16 * params / 1e6,
                     "layer outputs per photograph (M values)": values / 1e6,
                     "lecture 3's estimate, batch 16 (GB)": 16 * values * 2 / 1e9,
                     "measured peak, 16-bit (GB)": float("nan") if cost is None else cost.loc[n, "peak GB, 16-bit"]}
    memory = pd.DataFrame(memory).T
    print("3. Where the memory is: per parameter 4 float32 numbers; per photograph every layer's output, "
          "2 bytes in 16 bits\n", memory.round(2))
    Path("models").mkdir(exist_ok=True)
    picture(facts, cost, memory, "models/backbones.png")


if __name__ == "__main__":
    main()