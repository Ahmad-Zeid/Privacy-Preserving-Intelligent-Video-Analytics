"""OSNet (omni-scale network) for person re-ID.

Ported from torchreid (github.com/KaiyangZhou/deep-person-reid, torchreid/models/osnet.py),
Copyright (c) 2018 Kaiyang Zhou, MIT License. Only osnet_x1_0 / osnet_x0_25 are kept, the code is
tidied for this repo, and layer names are unchanged so torchreid's ImageNet checkpoints load as-is.

Reference: Zhou et al., Omni-Scale Feature Learning for Person Re-Identification, ICCV 2019.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# torchreid's ImageNet-pretrained checkpoints (Google Drive; download with `gdown`).
IMAGENET_URLS = {
    "osnet_x1_0": "https://drive.google.com/uc?id=1LaG1EJpHrxdAxKnSCJ_i0u-nbxSAeiFY",
    "osnet_x0_25": "https://drive.google.com/uc?id=1rb8UN5ZzPKRc_xvtHlyDh-cSz88YX9hs",
}
WIDTHS = {"osnet_x1_0": [64, 256, 384, 512], "osnet_x0_25": [16, 64, 96, 128]}


class ConvLayer(nn.Module):
    """conv + bn + relu."""

    def __init__(self, cin, cout, k, stride=1, padding=0, groups=1, IN=False):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, padding, bias=False, groups=groups)
        self.bn = nn.InstanceNorm2d(cout, affine=True) if IN else nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    def __init__(self, cin, cout, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, stride, 0, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    """1x1 conv + bn, no activation."""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, stride, 0, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.bn(self.conv(x))


class LightConv3x3(nn.Module):
    """1x1 (linear) + depthwise 3x3 (non-linear)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 1, 1, 0, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False, groups=cout)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv2(self.conv1(x))))


class ChannelGate(nn.Module):
    """Channel-wise gates conditioned on the input (shared across the four streams)."""

    def __init__(self, cin, reduction=16):
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(cin, cin // reduction, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(cin // reduction, cin, 1, bias=True)
        self.gate_activation = nn.Sigmoid()

    def forward(self, x):
        g = self.fc2(self.relu(self.fc1(self.global_avgpool(x))))
        return x * self.gate_activation(g)


class OSBlock(nn.Module):
    """Omni-scale block: four streams with 1-4 stacked light 3x3 convs, fused by a shared gate."""

    def __init__(self, cin, cout, IN=False, bottleneck_reduction=4):
        super().__init__()
        mid = cout // bottleneck_reduction
        self.conv1 = Conv1x1(cin, mid)
        self.conv2a = LightConv3x3(mid, mid)
        self.conv2b = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(2)])
        self.conv2c = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(3)])
        self.conv2d = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(4)])
        self.gate = ChannelGate(mid)
        self.conv3 = Conv1x1Linear(mid, cout)
        self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None
        self.IN = nn.InstanceNorm2d(cout, affine=True) if IN else None

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        x1 = self.conv1(x)
        x2 = sum(self.gate(m(x1)) for m in (self.conv2a, self.conv2b, self.conv2c, self.conv2d))
        out = self.conv3(x2) + identity
        if self.IN is not None:
            out = self.IN(out)
        return F.relu(out)


class OSNet(nn.Module):
    """In train mode returns (logits, features); in eval mode returns features (B, feature_dim)."""

    def __init__(self, num_classes: int, channels: list[int], feature_dim: int = 512):
        super().__init__()
        layers = [2, 2, 2]
        self.conv1 = ConvLayer(3, channels[0], 7, stride=2, padding=3)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = self._make_layer(layers[0], channels[0], channels[1], reduce=True)
        self.conv3 = self._make_layer(layers[1], channels[1], channels[2], reduce=True)
        self.conv4 = self._make_layer(layers[2], channels[2], channels[3], reduce=False)
        self.conv5 = Conv1x1(channels[3], channels[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels[3], feature_dim), nn.BatchNorm1d(feature_dim), nn.ReLU(inplace=True)
        )
        self.feature_dim = feature_dim
        self.classifier = nn.Linear(feature_dim, num_classes)
        self._init_params()

    @staticmethod
    def _make_layer(n, cin, cout, reduce):
        blocks = [OSBlock(cin, cout)] + [OSBlock(cout, cout) for _ in range(1, n)]
        if reduce:
            blocks.append(nn.Sequential(Conv1x1(cout, cout), nn.AvgPool2d(2, stride=2)))
        return nn.Sequential(*blocks)

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d | nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.maxpool(self.conv1(x))
        x = self.conv5(self.conv4(self.conv3(self.conv2(x))))
        v = self.fc(self.global_avgpool(x).flatten(1))
        if not self.training:
            return v
        return self.classifier(v), v


def build_osnet(name: str = "osnet_x1_0", num_classes: int = 1000) -> OSNet:
    if name not in WIDTHS:
        raise ValueError(f"unknown OSNet variant {name!r}; choose from {sorted(WIDTHS)}")
    return OSNet(num_classes, WIDTHS[name])


def load_pretrained(model: nn.Module, path: str | Path) -> tuple[list[str], list[str]]:
    """Copy every weight whose name and shape match (the ImageNet classifier is skipped).

    Returns (loaded, skipped) layer names so the caller can log them.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    own = model.state_dict()
    loaded, skipped, new = [], [], OrderedDict()
    for k, v in state.items():
        k = k.removeprefix("module.")
        if k in own and own[k].shape == v.shape:
            new[k] = v
            loaded.append(k)
        else:
            skipped.append(k)
    if not loaded:
        raise RuntimeError(f"no weights in {path} match the model; wrong checkpoint?")
    own.update(new)
    model.load_state_dict(own)
    return loaded, skipped
