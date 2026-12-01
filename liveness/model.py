"""The liveness classifier: an ImageNet-pretrained CNN whose last layer is replaced by ONE
output, the REAL/FAKE logit (sigmoid(logit) = probability that the face is live).

Transfer learning, in the network's own terms. ResNet-18 is a stack of stages, from the
input to the output:

    stem (conv1 + bn1)  edges, colour blobs                         generic for every image
    layer1, layer2      small textures and patterns                 generic
    layer3, layer4      object parts, ImageNet-specific concepts    task-specific
    fc (our new head)   REAL/FAKE

`set_trainable(n)` trains the head plus the top `n` stages and freezes the rest. Frozen stages
keep their ImageNet weights AND their BatchNorm statistics (BatchNorm layers inside frozen
stages stay in eval mode, see `train()`), so the features they deliver do not drift.
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from . import config

ARCHS = ("resnet18", "mobilenet_v3_large")
DEFAULT_ARCH = "resnet18"
HEAD_DROPOUT = 0.2


def _build(arch: str, pretrained: bool) -> nn.Module:
    if arch == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        # the 1000-class ImageNet layer is replaced by our single REAL/FAKE output
        net.fc = nn.Sequential(nn.Dropout(HEAD_DROPOUT), nn.Linear(net.fc.in_features, 1))
    elif arch == "mobilenet_v3_large":
        net = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        net.classifier[3] = nn.Linear(net.classifier[3].in_features, 1)
    else:
        raise ValueError(f"unknown arch {arch!r}, choose from {ARCHS}")
    return net


def _stages(arch: str, net: nn.Module) -> list[tuple[str, list[nn.Module]]]:
    """Backbone stages from input to output (the head is not included)."""
    if arch == "resnet18":
        return [("stem (conv1+bn1)", [net.conv1, net.bn1]), ("layer1", [net.layer1]), ("layer2", [net.layer2]),
                ("layer3", [net.layer3]), ("layer4", [net.layer4])]
    f = net.features
    return [("stem", [f[0]]), ("blocks 1-3", list(f[1:4])), ("blocks 4-6", list(f[4:7])),
            ("blocks 7-12", list(f[7:13])), ("blocks 13-16 + fc 960->1280", list(f[13:17]) + [net.classifier[0]])]


def _head(arch: str, net: nn.Module) -> nn.Module:
    return net.fc if arch == "resnet18" else net.classifier[3]


def _count(modules) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())


class LivenessNet(nn.Module):
    def __init__(self, arch: str = DEFAULT_ARCH, pretrained: bool = True):
        super().__init__()
        self.arch = arch
        self.net = _build(arch, pretrained)
        self.n_trainable_stages = 0
        self.set_trainable(0)

    # -- structure
    def stages(self) -> list[tuple[str, list[nn.Module]]]:
        return _stages(self.arch, self.net)

    @property
    def head(self) -> nn.Module:
        return _head(self.arch, self.net)

    def frozen_stages(self) -> list[tuple[str, list[nn.Module]]]:
        st = self.stages()
        return st[:len(st) - self.n_trainable_stages]

    # -- freezing
    def set_trainable(self, n_top: int) -> None:
        """Train the head + the top `n_top` backbone stages; freeze everything else.
        n_top = 0: head only; n_top = len(stages()): the whole network."""
        st = self.stages()
        if not 0 <= n_top <= len(st):
            raise ValueError(f"n_top must be 0..{len(st)}")
        for p in self.net.parameters():
            p.requires_grad = False
        for _, mods in st[len(st) - n_top:]:
            for m in mods:
                for p in m.parameters():
                    p.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True
        self.n_trainable_stages = n_top
        self.train(self.training)

    def train(self, mode: bool = True) -> "LivenessNet":
        """Like nn.Module.train(), but BatchNorm in FROZEN stages always stays in eval mode,
        so it keeps using (and never updates) its ImageNet running mean/variance."""
        super().train(mode)
        if mode:
            for _, mods in self.frozen_stages():
                for m in mods:
                    for bn in m.modules():
                        if isinstance(bn, nn.modules.batchnorm._BatchNorm):
                            bn.eval()
        return self

    def trainable_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """(head parameters, trainable backbone parameters): they get different learning rates."""
        head = [p for p in self.head.parameters() if p.requires_grad]
        head_ids = {id(p) for p in head}
        backbone = [p for p in self.net.parameters() if p.requires_grad and id(p) not in head_ids]
        return head, backbone

    def layer_table(self) -> list[dict]:
        rows = [{"part": name, "params": _count(mods), "trainable": i >= len(self.stages()) - self.n_trainable_stages}
                for i, (name, mods) in enumerate(self.stages())]
        rows.append({"part": "head (new REAL/FAKE layer)", "params": _count([self.head]), "trainable": True})
        return rows

    def describe(self) -> str:
        rows = self.layer_table()
        lines = [f"{self.arch}: what is frozen and what is trained"]
        for r in rows:
            lines.append(f"  {r['part']:30s} {r['params']:>11,d} params  {'TRAINED' if r['trainable'] else 'frozen'}")
        n_train = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in self.net.parameters())
        lines.append(f"  trainable {n_train:,d} of {n_all:,d} parameters ({n_train / n_all:.1%}), "
                     f"frozen {n_all - n_train:,d}")
        return "\n".join(lines)

    # -- inference
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Batch of normalised images -> one REAL/FAKE logit per image."""
        return self.net(x)[:, 0]


# ----------------------------------------------------------------------------- running the model
def autocast(device: torch.device):
    """bfloat16 mixed precision on the GPU (about 2x faster, no loss scaling needed); fp32 on the CPU."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.inference_mode()
def predict(model: LivenessNet, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(logits, targets, dataset row indices) for every item of a DataLoader."""
    model.eval()
    logits, targets, idx = [], [], []
    for x, y, i in loader:
        x = x.to(device, non_blocking=True)
        if device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        with autocast(device):
            out = model(x)
        logits.append(out.float().cpu())
        targets.append(y)
        idx.append(i)
    return torch.cat(logits).numpy(), torch.cat(targets).numpy(), torch.cat(idx).numpy()


# ----------------------------------------------------------------------------- checkpoints
def save_checkpoint(path: Path, model: LivenessNet, **extra) -> None:
    """Weights + everything needed to prepare the input exactly as in training."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "arch": model.arch,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "img_size": config.IMG_SIZE,
        "crop_scale": config.CROP_SCALE,
        "detector": config.DETECTOR,
        "mean": list(config.IMAGENET_MEAN),
        "std": list(config.IMAGENET_STD),
        "threshold": 0.5,  # replaced by the threshold chosen on the validation people (evaluation step)
        **extra,
    }
    tmp = path.with_suffix(".part")
    torch.save(ckpt, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[LivenessNet, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = LivenessNet(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    for key, current in (("img_size", config.IMG_SIZE), ("crop_scale", config.CROP_SCALE),
                         ("detector", config.DETECTOR)):
        if ckpt.get(key) != current:
            print(f"WARNING: model was trained with {key}={ckpt.get(key)}, config.py now has {current}: "
                  "faces would be prepared differently than in training")
    return model, ckpt
