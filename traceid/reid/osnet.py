"""OSNet-AIN: a lightweight person re-identification network (cue 1: appearance).

Architecture from Zhou et al., "Omni-Scale Feature Learning for Person Re-Identification"
(ICCV 2019) and "Learning Generalisable Omni-Scale Representations for Person
Re-Identification" (TPAMI 2021), re-implemented here with the same layer names as
Torchreid so its pretrained weights load directly.

Weights: LibreYOLO/LibreReID-osnet on Hugging Face (MIT). They are Torchreid's
multi-source checkpoints, trained on MSMT17 + DukeMTMC-reID + CUHK03, classifier removed.
Those datasets are research-only; see docs/ethics.md.

Key ideas worth understanding:
- **Omni-scale block (OSBlock)**: four parallel streams of 1..4 stacked 3x3 convolutions see
  the person at different scales (a shoe vs. a whole coat). A learned *gate* mixes them per
  channel, so the network decides which scale matters for each feature.
- **Lightweight 3x3 (LightConv3x3)**: a 1x1 conv followed by a depthwise 3x3 conv. Far fewer
  parameters than a normal 3x3 conv, which is why the whole model is ~2.2M parameters.
- **Instance normalisation (the "AIN" part)**: normalises away per-image style such as
  lighting and colour cast, which helps when the camera differs from the training data.
- **Output**: a 512-number embedding after a final ReLU, so every value is >= 0 and the
  cosine similarity of two embeddings is between 0 and 1.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

WEIGHTS_DIR = Path("weights")
_HF = "https://huggingface.co/LibreYOLO/LibreReID-osnet/resolve/main"

# name -> (url, sha256, channels)
MODELS = {
    "osnet_ain_x0_25": (f"{_HF}/osnet_ain_x0_25.pt",
                        "ce171fe160b3608f5e4c19489774991419be965b1d6f4bdccc4b4cfd2ef95347",
                        [16, 64, 96, 128]),
    "osnet_ain_x0_5": (f"{_HF}/osnet_ain_x0_5.pt",
                       "510bcebae21bd0c0fcc7df388e97d2f687a9ee4befa4394d6fb1fb19aac0bce2",
                       [32, 128, 192, 256]),
    "osnet_ain_x0_75": (f"{_HF}/osnet_ain_x0_75.pt",
                        "57b31d7f806edac586540e08e98c589f0010ad7876dacf4af013deaa284dd26d",
                        [48, 192, 288, 384]),
    "osnet_ain_x1_0": (f"{_HF}/osnet_ain_x1_0.pt",
                       "34c24e98b6b70c8b62480f846fd0d581aa2fd1535bc0276aecf1f10430b731d1",
                       [64, 256, 384, 512]),
}

INPUT_SIZE = (256, 128)  # height, width: the standard ReID crop shape
MEAN = (0.485, 0.456, 0.406)  # ImageNet statistics, RGB order
STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------- layers

class ConvLayer(nn.Module):
    """Conv + norm + ReLU. `IN=True` uses instance norm instead of batch norm."""

    def __init__(self, cin, cout, kernel_size, stride=1, padding=0, groups=1,
                 IN=False):  # noqa: N803  (Torchreid's argument name)
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel_size, stride=stride, padding=padding,
                              bias=False, groups=groups)
        self.bn = nn.InstanceNorm2d(cout, affine=True) if IN else nn.BatchNorm2d(cout)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    def __init__(self, cin, cout, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, stride=stride, padding=0, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    """1x1 conv + optional batch norm, no activation (used before a residual sum)."""

    def __init__(self, cin, cout, stride=1, bn=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(cout) if bn else None

    def forward(self, x):
        x = self.conv(x)
        return self.bn(x) if self.bn is not None else x


class LightConv3x3(nn.Module):
    """1x1 conv then depthwise 3x3 conv: a cheap 3x3."""

    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False, groups=cout)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv2(self.conv1(x))))


class LightConvStream(nn.Module):
    """`depth` stacked LightConv3x3: a larger receptive field, i.e. a larger scale."""

    def __init__(self, cin, cout, depth):
        super().__init__()
        layers = [LightConv3x3(cin, cout)] + [LightConv3x3(cout, cout) for _ in range(depth - 1)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class ChannelGate(nn.Module):
    """Squeeze-and-excitation style gate: one weight in (0, 1) per channel."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=True, padding=0)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=True, padding=0)
        self.gate_activation = nn.Sigmoid()

    def forward(self, x):
        g = self.gate_activation(self.fc2(self.relu(self.fc1(self.global_avgpool(x)))))
        return x * g


class OSBlock(nn.Module):
    """Omni-scale residual block: 4 streams (scales), gated and summed."""

    def __init__(self, cin, cout, reduction=4, T=4):  # noqa: N803
        super().__init__()
        mid = cout // reduction
        self.conv1 = Conv1x1(cin, mid)
        self.conv2 = nn.ModuleList([LightConvStream(mid, mid, t) for t in range(1, T + 1)])
        self.gate = ChannelGate(mid)
        self.conv3 = Conv1x1Linear(mid, cout)
        self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None

    def forward(self, x):
        identity = x
        x1 = self.conv1(x)
        x2 = sum(self.gate(stream(x1)) for stream in self.conv2)
        x3 = self.conv3(x2)
        if self.downsample is not None:
            identity = self.downsample(identity)
        return F.relu(x3 + identity)


class OSBlockINin(nn.Module):
    """Omni-scale block with instance norm inside the residual branch (the AIN variant)."""

    def __init__(self, cin, cout, reduction=4, T=4):  # noqa: N803
        super().__init__()
        mid = cout // reduction
        self.conv1 = Conv1x1(cin, mid)
        self.conv2 = nn.ModuleList([LightConvStream(mid, mid, t) for t in range(1, T + 1)])
        self.gate = ChannelGate(mid)
        self.conv3 = Conv1x1Linear(mid, cout, bn=False)
        self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None
        self.IN = nn.InstanceNorm2d(cout, affine=True)

    def forward(self, x):
        identity = x
        x1 = self.conv1(x)
        x2 = sum(self.gate(stream(x1)) for stream in self.conv2)
        x3 = self.IN(self.conv3(x2))
        if self.downsample is not None:
            identity = self.downsample(identity)
        return F.relu(x3 + identity)


class OSNetAIN(nn.Module):
    """Feature extractor only (no identity classifier): image -> 512-d embedding."""

    BLOCKS = [[OSBlockINin, OSBlockINin], [OSBlock, OSBlockINin], [OSBlockINin, OSBlock]]

    def __init__(self, channels: list[int], feature_dim: int = 512):
        super().__init__()
        c = channels
        self.conv1 = ConvLayer(3, c[0], 7, stride=2, padding=3, IN=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = self._make_layer(self.BLOCKS[0], c[0], c[1])
        self.pool2 = nn.Sequential(Conv1x1(c[1], c[1]), nn.AvgPool2d(2, stride=2))
        self.conv3 = self._make_layer(self.BLOCKS[1], c[1], c[2])
        self.pool3 = nn.Sequential(Conv1x1(c[2], c[2]), nn.AvgPool2d(2, stride=2))
        self.conv4 = self._make_layer(self.BLOCKS[2], c[2], c[3])
        self.conv5 = Conv1x1(c[3], c[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(c[3], feature_dim), nn.BatchNorm1d(feature_dim),
                                nn.ReLU())

    @staticmethod
    def _make_layer(blocks, cin, cout):
        layers = [blocks[0](cin, cout)] + [b(cout, cout) for b in blocks[1:]]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        x = self.conv5(self.conv4(x))
        v = self.global_avgpool(x).flatten(1)
        return self.fc(v)


# ---------------------------------------------------------------------------- loading

def _download(url: str, dest: Path, sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for {dest.name}: got {digest}, expected {sha256}")
    tmp.replace(dest)


def load_osnet(name: str = "osnet_ain_x1_0", device: str | None = None) -> OSNetAIN:
    """Build OSNet-AIN, download its weights if needed (checksum-verified), load them strictly."""
    if name not in MODELS:
        raise ValueError(f"Unknown ReID model {name!r}; choose from {sorted(MODELS)}")
    url, sha, channels = MODELS[name]
    path = WEIGHTS_DIR / f"{name}.pt"
    if not path.exists():
        _download(url, path, sha)

    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()
             if not k.startswith(("classifier.", "module.classifier."))}

    model = OSNetAIN(channels)
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if not k.endswith("num_batches_tracked")]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            "OSNet weights do not match the architecture.\n"
            f"  missing ({len(missing)}): {missing[:8]}\n"
            f"  unexpected ({len(result.unexpected_keys)}): {result.unexpected_keys[:8]}"
        )
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    return model.to(device).eval()


class Embedder:
    """Turns person crops (BGR uint8, any size) into L2-normalised 512-d embeddings."""

    def __init__(self, name: str = "osnet_ain_x1_0", device: str | None = None):
        self.name = name
        self.model = load_osnet(name, device)
        self.device = next(self.model.parameters()).device
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, crops_rgb_256x128: list) -> torch.Tensor:
        """`crops` must already be RGB uint8 arrays of shape (256, 128, 3)."""
        import numpy as np

        batch = torch.from_numpy(np.stack(crops_rgb_256x128)).to(self.device)
        batch = batch.permute(0, 3, 1, 2).float().div_(255.0)
        batch = (batch - self.mean) / self.std
        return F.normalize(self.model(batch), dim=1).cpu()
