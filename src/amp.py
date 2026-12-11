"""AMP, automatic mixed precision (lecture 3, part 3): lab 7, TASK 1.

The forward pass runs in a 16-bit format, the weights and the optimiser stay
in float32 ("mixed"); torch.autocast picks which operations are safe in 16
bits ("automatic"). Which 16-bit format depends on the GPU:

* float16 on Volta and Turing (compute capability 7, such as the T4 of Kaggle
  and Colab), whose Tensor Cores know float16 but not bfloat16. Its range is
  small: gradients below about 6e-8 become zero. So the loss is multiplied by
  a large scale before the backward pass, and the gradients divided by it
  again before anything looks at them (a GradScaler, Micikevicius et al. 2018).
* bfloat16 from Ampere on (compute capability 8 and later): it has float32's
  range, so nothing underflows and no scaler is needed. This is what the
  reference did already.
* Nothing on older GPUs (Kaggle's P100), and never on a CPU: full precision.

    python -m src.amp --check      # TASK 1's check: seconds; on a GPU it also trains 30 float16 steps

src/train.py and src/config.py use this file once the README's step 1 is done.
"""
from __future__ import annotations

import sys

import torch


def amp_dtype(dev: torch.device, amp=True):
    """The 16-bit format of mixed precision on `dev`, or None for full precision.

    `amp` is the config's train.amp: true (choose by the GPU), false, or
    "fp16" / "bf16" to force one.
    """
    if not amp or dev.type != "cuda":
        return None
    if amp in ("fp16", "bf16"):
        return torch.float16 if amp == "fp16" else torch.bfloat16
    major, minor = torch.cuda.get_device_capability(dev)       # (7, 5) on a T4, (8, 9) on an RTX 40x0
    
    if major >= 8:
        return torch.bfloat16                  # TODO 1: bfloat16 from compute capability 8 on
    
    return torch.float16 if major == 7 else None                  # TODO 2: float16 on compute capability 7, None (full precision) below it


def autocast(dev: torch.device, amp=True):
    """The forward pass in the format amp_dtype chooses; an autocast that does nothing where it chooses None."""
    dtype = amp_dtype(dev, amp)
    return torch.autocast(dev.type, dtype=dtype or torch.float32, enabled=dtype is not None)

def grad_scaler(dev: torch.device, amp=True) -> torch.amp.GradScaler:
    """A GradScaler that is on only where it is needed. A scaler that is off passes everything through."""
    return torch.amp.GradScaler(
        dev.type,
        enabled=amp_dtype(dev, amp) == torch.float16
    )

def backward_and_step(loss: torch.Tensor, model: torch.nn.Module, opt: torch.optim.Optimizer,
                      scaler: torch.amp.GradScaler, clip: float = 1.0) -> None:
    """One update from a loss: the backward pass, the gradient norm clipped at `clip`, the optimiser's step.

    Correct with a scaler that is on (float16) and one that is off (bfloat16,
    float32): an off scaler multiplies by 1 and steps every time.
    """
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()                  # TODO 4: the backward pass, of the scaled loss
    scaler.unscale_(opt)                  # TODO 5: the gradients back to their true size, before the clipping looks at them
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    scaler.step(opt)                  # TODO 6: the optimiser's step, through the scaler (it skips a step whose gradients overflowed)
    scaler.update()                  # TODO 7: the scale's update for the next step


# ---------------------------------------------------------------- the check

class _Recorder:
    """A stand-in GradScaler with a fixed scale of 1024 that records what is called, in which order."""

    def __init__(self, model: torch.nn.Module):
        self.calls, self.model, self.norm_at_unscale = [], model, None

    def scale(self, loss):
        self.calls.append("scale")
        return loss * 1024.0

    def unscale_(self, opt):
        self.calls.append("unscale_")
        for p in self.model.parameters():
            p.grad /= 1024.0
        self.norm_at_unscale = float(torch.cat([p.grad.flatten() for p in self.model.parameters()]).norm())

    def step(self, opt):
        self.calls.append("step")
        opt.step()

    def update(self):
        self.calls.append("update")


def check() -> bool:
    ok = True

    def report(passed: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + what)

    name = {torch.bfloat16: "bfloat16", torch.float16: "float16", None: "full precision"}
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    real = torch.cuda.get_device_capability
    try:
        for cap, want in [((9, 0), torch.bfloat16), ((8, 6), torch.bfloat16), ((8, 0), torch.bfloat16),
                          ((7, 5), torch.float16), ((7, 0), torch.float16), ((6, 1), None)]:
            torch.cuda.get_device_capability = lambda d=None, c=cap: c      # a pretend GPU
            got = amp_dtype(cuda, True)
            report(got == want, f"amp_dtype, compute capability {cap[0]}.{cap[1]}: {name.get(got, got)} "
                                f"(expected {name[want]})")
    except Exception as e:                                                  # an unsolved TODO lands here
        report(False, f"amp_dtype: {type(e).__name__}: {e}")
    finally:
        torch.cuda.get_device_capability = real
    report(amp_dtype(cuda, False) is None and amp_dtype(cpu, True) is None,
           "amp_dtype: full precision when train.amp is false, and on a CPU")

    try:
        report(not grad_scaler(cpu, True).is_enabled(), "grad_scaler: off on a CPU")
        if torch.cuda.is_available():
            fp16 = amp_dtype(cuda, True) == torch.float16
            report(grad_scaler(cuda, True).is_enabled() == fp16 and grad_scaler(cuda, "fp16").is_enabled()
                   and not grad_scaler(cuda, "bf16").is_enabled(),
                   "grad_scaler: on for float16 only (this GPU, and forced fp16 / bf16)")
    except Exception as e:
        report(False, f"grad_scaler: {type(e).__name__}: {e}")

    try:
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        before = [p.detach().clone() for p in model.parameters()]
        x, y = torch.randn(8, 4), torch.full((8, 1), 50.0)          # far off: a gradient norm far above 1
        rec = _Recorder(model)
        backward_and_step(torch.nn.functional.mse_loss(model(x), y), model, opt, rec, clip=1.0)
        report(rec.calls == ["scale", "unscale_", "step", "update"],
               f"backward_and_step calls scale, unscale_, step, update in this order: {rec.calls}")
        moved = float(torch.cat([(p.detach() - b).flatten() for p, b in zip(model.parameters(), before)]).norm())
        report(rec.norm_at_unscale is not None and rec.norm_at_unscale > 10 and abs(moved - 0.1) < 1e-4,
               f"the clipping sees the true gradients: the step is lr x 1 = 0.1 long ({moved:.4g}); "
               "much shorter means it clipped before unscale_")
        off = torch.amp.GradScaler("cpu", enabled=False)
        loss = torch.nn.functional.mse_loss(model(x), y)
        backward_and_step(loss, model, opt, off)
        report(all(p.grad is not None for p in model.parameters()), "backward_and_step with a scaler that is off")
    except Exception as e:
        report(False, f"backward_and_step: {type(e).__name__}: {e}")

    if torch.cuda.is_available() and ok:
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Conv2d(1, 8, 3, stride=2), torch.nn.ReLU(),
                                  torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 1)).to(cuda)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        scaler = grad_scaler(cuda, "fp16")
        x = torch.rand(16, 1, 64, 64, device=cuda)
        y = x.mean((1, 2, 3)).unsqueeze(1) * 3
        losses = []
        for _ in range(30):
            with autocast(cuda, "fp16"):
                out = net(x)
            loss = torch.nn.functional.mse_loss(out.float(), y)
            backward_and_step(loss, net, opt, scaler)
            losses.append(loss.item())
        report(all(map(torch.isfinite, map(torch.tensor, losses))) and losses[-1] < 0.5 * losses[0],
               f"30 float16 steps on this GPU with a real GradScaler: loss {losses[0]:.3f} -> {losses[-1]:.3f}, "
               f"scale {scaler.get_scale():.0f}")
    return ok


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        sys.exit(0 if check() else 1)
    print(__doc__)