"""The network: lab 4's SmallCNN, how the config builds it, and how a checkpoint gives it back.

The network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

# lab 6: the statistics the ImageNet networks were trained with, per RGB channel
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Lab 4's network: a strided stem, conv-pool blocks, average and maximum pooling, one logit.

    The 7 x 7 stride-4 stem reads every pixel of the 768 px page and hands a
    192 px map to the blocks; that is what made 768 px affordable in lab 4.
    The pooling concatenates the mean over all positions ("how sharp is the
    page overall") with the maximum ("how strong is the strongest response
    anywhere"). The forward pass returns a logit; src/loss.py turns it into a
    prediction.

    The network standardises its own input with the mean and standard
    deviation of the training pixels, stored in the checkpoint, so that
    prediction cannot forget to do it.
    """

    def __init__(self, widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7,
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        layers = [conv_block(1, widths[0], stride=stem_stride, kernel=stem_kernel)]
        for c_in, c_out in zip(widths[:-1], widths[1:], strict=True):
            layers += [conv_block(c_in, c_out), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        # He initialisation for the ReLU stack (lecture 4); the head starts
        # with tiny weights and its bias at logit(prior), so that step 0
        # predicts the training mean instead of 0.5.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features((x - self.in_mean) / self.in_std)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)

def split_backbone(arch: str, pretrained: bool) -> tuple[nn.Module, nn.Module, int]:
    """A torchvision ImageNet network cut in two: the trunk, the last stage, and that stage's width."""
    net = getattr(models, arch)(weights="DEFAULT" if pretrained else None)   # None: random weights
    if arch.startswith("resnet"):
        trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)                 # TODO 1: the input block, then layer1, layer2, layer3
        return trunk, net.layer4, net.fc.in_features                       # TODO 2: the tail (layer4) and its output width
    if arch.startswith(("efficientnet", "convnext")):
        return net.features[:6], net.features[6:], net.classifier[-1].in_features
    raise ValueError(f"unknown backbone {arch!r}")


class PretrainedCNN(nn.Module):
    """An ImageNet network with its classifier replaced by lab 4's head: one logit."""

    def __init__(self, arch: str = "resnet18",
             pretrained: bool = True,
             freeze: str = "none",
             dropout: float = 0.0,
             prior: float = 0.5,
             multiscale: bool = False,
             hidden_dim: int = 128,
             residual_multiscale: bool = False):
        super().__init__()
        self.trunk, self.tail, width = split_backbone(arch, pretrained)
        self.drop = nn.Dropout(dropout)
        self.multiscale = multiscale
        self.residual_multiscale = residual_multiscale

        if self.residual_multiscale:
            if arch != "convnext_tiny":
                raise ValueError("Residual multiscale requires convnext_tiny")

            self.head = nn.Linear(2 * width, 1)

            self.stage_norms = nn.ModuleList([
                nn.LayerNorm(192),
                nn.LayerNorm(384),
                nn.LayerNorm(768),
                nn.LayerNorm(1536)
            ])

            self.residual_head = nn.Sequential(
                nn.Linear(2880, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1)
            )

            nn.init.zeros_(self.residual_head[-1].weight)
            nn.init.zeros_(self.residual_head[-1].bias)

        elif self.multiscale:
            if arch != "convnext_tiny":
                raise ValueError("Multiscale is supported for convnext_tiny only")

            self.head = nn.Sequential(
                nn.Linear(2880, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1)
            )

        else:
            self.head = nn.Linear(2 * width, 1)                      # TODO 3: [mean | max] of `width` channels in, 1 out
        # TODO 4: two buffers, rgb_mean and rgb_std, from IMAGENET_MEAN and IMAGENET_STD, shape (1, 3, 1, 1)
        self.register_buffer("rgb_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        # the head starts as SmallCNN's does: the untrained network predicts the training mean
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        output_layer = (
            self.head[-1]
            if self.multiscale and not self.residual_multiscale
            else self.head
        )

        nn.init.normal_(output_layer.weight, std=1e-3)
        nn.init.constant_(output_layer.bias, math.log(p / (1 - p)))
        # TASK 2a: the parts that do not learn
        self.frozen = {"none": [], "trunk": [self.trunk], "backbone": [self.trunk, self.tail]}[freeze]
        for part in self.frozen:
            part.requires_grad_(False)                                           # TODO 8: no gradient for this part                               
    
    def train(self, mode: bool = True) -> "PretrainedCNN":
        super().train(mode)
        for part in self.frozen:
            part.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.expand(-1, 3, -1, -1) - self.rgb_mean) / self.rgb_std

        if self.residual_multiscale:
            features = []

            for i, layer in enumerate(self.trunk):
                x = layer(x)

                if i in (1, 3, 5):
                    pooled = torch.cat([
                        x.mean(dim=(2, 3)),
                        x.amax(dim=(2, 3))
                    ], dim=1)

                    features.append(pooled)

            x = self.tail(x)

            last = torch.cat([
                x.mean(dim=(2, 3)),
                x.amax(dim=(2, 3))
            ], dim=1)

            features.append(last)

            base_logit = self.head(self.drop(last))

            normalized = [
                norm(feature)
                for norm, feature in zip(self.stage_norms, features)
            ]

            fused = torch.cat(normalized, dim=1)

            correction = self.residual_head(fused)

            return (base_logit + correction).squeeze(1)

        if self.multiscale:
            features = []

            for i, layer in enumerate(self.trunk):
                x = layer(x)

                if i in (1, 3, 5):
                    features.append(x.mean(dim=(2, 3)))
                    features.append(x.amax(dim=(2, 3)))

            x = self.tail(x)

            features.append(x.mean(dim=(2, 3)))
            features.append(x.amax(dim=(2, 3)))

            f = torch.cat(features, dim=1)

            return self.head(f).squeeze(1)

        f = self.tail(self.trunk(x))
        f = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)

        return self.head(self.drop(f)).squeeze(1)

def build_model(cfg: dict, prior: float = 0.5, pretrained: bool = True) -> nn.Module:
    """The network the config names. `pretrained=False` only skips the ImageNet download
    (load_checkpoint overwrites every weight anyway)."""
    m = cfg["model"]
    name = m.get("name", "smallcnn")
    if name == "smallcnn":
        return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior)
    return PretrainedCNN(
        name,
        pretrained=pretrained and m.get("pretrained", True),
        freeze=m.get("freeze", "none"),
        dropout=m.get("dropout", 0.0),
        prior=prior,
        multiscale=m.get("multiscale", False),
        hidden_dim=m.get("hidden_dim", 128),
        residual_multiscale=m.get("residual_multiscale", False)
    )

def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model, cfg
