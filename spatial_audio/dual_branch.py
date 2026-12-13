"""Semantic/spatial dual-branch architecture and lightweight semantic backbones.

The class branch is fed a direction-free power spectrum, so sound identity cannot
be inferred from which ear is louder.  That representation is invariant to an L/R
swap by construction, which also means the semantic branch runs once under mirror
TTA while only the spatial branch runs twice.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn

from .baseline_ref import ConvNormActivation, DepthwiseSeparableBlock
from .models import count_macs, count_parameters

# Shared stage plan so every semantic backbone is compared at the same resolution.
SEMANTIC_STRIDES = ((1, 1), (2, 2), (1, 1), (2, 2), (1, 1), (2, 2))


def semantic_features(
    spectra: torch.Tensor, mel: torch.Tensor, eps: float = 1e-6, dynamic_range_db: float = 80.0
) -> torch.Tensor:
    """Direction-free log-mel of the summed stereo power: [B, 1, n_mels, T].

    P_sem = (|X_L|^2 + |X_R|^2) / 2, so swapping the ears leaves it untouched.
    Normalisation matches the baseline's fixed per-clip dB reference.
    """
    power = spectra.abs().square().mean(dim=1)  # [B, F, T]
    mel_power = torch.einsum("mf,bft->bmt", mel, power)
    mel_db = (10.0 / math.log(10.0)) * torch.log(mel_power.clamp_min(eps))
    reference = mel_db.flatten(1).amax(1).view(-1, 1, 1)
    silent = (mel_power.flatten(1).amax(1) <= eps * 10).view(-1, 1, 1)
    reference = torch.where(silent, torch.zeros_like(reference), reference)
    dr = dynamic_range_db
    log_mel = 2.0 * ((mel_db - reference).clamp(-dr, 0.0) + dr) / dr - 1.0
    return torch.nan_to_num(log_mel, nan=0.0, posinf=1.0, neginf=-1.0).unsqueeze(1).float()


class ECA(nn.Module):
    """Efficient channel attention: a 1D conv over globally pooled channels."""

    def __init__(self, channels: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, x):
        w = x.mean((2, 3)).unsqueeze(1)
        w = torch.sigmoid(self.conv(w)).squeeze(1)
        return x * w.unsqueeze(-1).unsqueeze(-1)


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1, self.fc2 = nn.Linear(channels, hidden), nn.Linear(hidden, channels)

    def forward(self, x):
        w = torch.sigmoid(self.fc2(nn.functional.silu(self.fc1(x.mean((2, 3))))))
        return x * w.unsqueeze(-1).unsqueeze(-1)


class ConvNeXtBlock(nn.Module):
    """Depthwise 7x7, LayerNorm, inverted bottleneck. Stride handled by a pre-conv."""

    def __init__(self, cin: int, cout: int, stride=(1, 1), expansion: int = 3):
        super().__init__()
        self.reduce = (
            ConvNormActivation(cin, cout, kernel_size=3, stride=stride)
            if stride != (1, 1) or cin != cout
            else nn.Identity()
        )
        self.dw = nn.Conv2d(cout, cout, 7, padding=3, groups=cout, bias=True)
        self.norm = nn.GroupNorm(1, cout)
        self.pw1 = nn.Conv2d(cout, cout * expansion, 1)
        self.pw2 = nn.Conv2d(cout * expansion, cout, 1)

    def forward(self, x):
        x = self.reduce(x)
        y = self.pw2(nn.functional.gelu(self.pw1(self.norm(self.dw(x)))))
        return x + y


class MBConvSEBlock(nn.Module):
    """Inverted residual with squeeze-excitation."""

    def __init__(self, cin: int, cout: int, stride=(1, 1), expansion: int = 3):
        super().__init__()
        hidden = int(cin * expansion)
        self.expand = ConvNormActivation(cin, hidden, kernel_size=1)
        self.depthwise = ConvNormActivation(
            hidden, hidden, kernel_size=3, stride=stride, groups=hidden
        )
        self.se = SqueezeExcite(hidden)
        self.project = nn.Sequential(nn.Conv2d(hidden, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.use_residual = stride == (1, 1) and cin == cout

    def forward(self, x):
        y = self.project(self.se(self.depthwise(self.expand(x))))
        return y + x if self.use_residual else y


def _scaled(channels: Sequence[int], width: float) -> tuple[int, ...]:
    return tuple(max(8, int(round(c * width / 4)) * 4) for c in channels)


class SemanticCNN(nn.Module):
    """Class-only encoder over the direction-free power mel."""

    BASE = (32, 48, 64, 64, 96, 96, 128)

    def __init__(
        self,
        backbone: str = "ds_cnn",
        width: float = 0.65,
        in_channels: int = 1,
        use_eca: bool = False,
    ):
        super().__init__()
        channels = _scaled(self.BASE, width)
        self.stem = ConvNormActivation(in_channels, channels[0], kernel_size=3, stride=(2, 2))
        block = {
            "ds_cnn": DepthwiseSeparableBlock,
            "convnext": ConvNeXtBlock,
            "mbconv_se": MBConvSEBlock,
        }[backbone]
        self.blocks = nn.Sequential(
            *[block(i, o, s) for i, o, s in zip(channels[:-1], channels[1:], SEMANTIC_STRIDES)]
        )
        self.attention = ECA(channels[-1]) if use_eca else nn.Identity()
        self.out_dim = channels[-1]

    def forward(self, x):
        return self.attention(self.blocks(self.stem(x))).mean((2, 3))


class SpatialCNNTrunk(nn.Module):
    """The official trunk, minus the heads, used as the azimuth encoder."""

    CHANNELS = (32, 48, 48, 64, 64, 96, 96, 128, 160)
    STRIDES = ((1, 1), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1))

    def __init__(self, in_channels: int = 5):
        super().__init__()
        c = self.CHANNELS
        self.stem = ConvNormActivation(in_channels, c[0], kernel_size=3, stride=(2, 2))
        self.blocks = nn.Sequential(
            *[DepthwiseSeparableBlock(i, o, s) for i, o, s in zip(c[:-1], c[1:], self.STRIDES)]
        )
        self.out_dim = c[-1]

    def forward(self, x):
        return self.blocks(self.stem(x)).mean((2, 3))


class DualBranchNet(nn.Module):
    """Separate semantic and spatial encoders with independent heads.

    ``late_fusion`` lets the azimuth head see the semantic embedding as context;
    the class head never sees spatial features either way.
    """

    def __init__(
        self,
        *,
        semantic_backbone="ds_cnn",
        semantic_width=0.65,
        spatial_channels=5,
        num_classes=8,
        num_azimuths=25,
        dropout=0.15,
        late_fusion=False,
        use_eca=False,
        supcon_dim=0,
    ):
        super().__init__()
        self.semantic = SemanticCNN(semantic_backbone, semantic_width, use_eca=use_eca)
        self.spatial = SpatialCNNTrunk(spatial_channels)
        self.dropout = nn.Dropout(dropout)
        self.late_fusion = late_fusion
        self.sound_head = nn.Linear(self.semantic.out_dim, num_classes)
        if late_fusion:
            fused = self.spatial.out_dim + self.semantic.out_dim
            self.azimuth_head = nn.Sequential(
                nn.Linear(fused, 128), nn.SiLU(), nn.Linear(128, num_azimuths)
            )
        else:
            self.azimuth_head = nn.Linear(self.spatial.out_dim, num_azimuths)
        self.projection = (
            nn.Sequential(
                nn.Linear(self.semantic.out_dim, 128), nn.SiLU(), nn.Linear(128, supcon_dim)
            )
            if supcon_dim
            else None
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def shared_parameters(self):
        """Parameters both tasks can push on. Disjoint branches share only the heads' input."""
        return list(self.semantic.parameters()) + list(self.spatial.parameters())

    def forward(self, spatial_x, semantic_x):
        sem = self.semantic(semantic_x)
        spa = self.spatial(spatial_x)
        sound = self.sound_head(self.dropout(sem))
        context = torch.cat([spa, sem], dim=-1) if self.late_fusion else spa
        azimuth = self.azimuth_head(self.dropout(context))
        return sound, azimuth, sem

    def semantic_embedding(self, semantic_x):
        return self.semantic(semantic_x)


def dual_branch_complexity(
    model: DualBranchNet, *, spatial_channels=5, n_mels=64, n_time=201, mirror_tta=True
) -> dict:
    """Semantic branch runs once even under mirror TTA; the spatial branch runs twice."""
    device = next(model.parameters()).device

    class _Semantic(nn.Module):
        def __init__(self, outer):
            super().__init__()
            self.semantic, self.sound_head = outer.semantic, outer.sound_head

        def forward(self, x):
            return self.sound_head(self.semantic(x))

    class _Spatial(nn.Module):
        def __init__(self, outer):
            super().__init__()
            self.spatial, self.azimuth_head = outer.spatial, outer.azimuth_head
            self.late_fusion = outer.late_fusion
            self.sem_dim = outer.semantic.out_dim

        def forward(self, x):
            h = self.spatial(x)
            if self.late_fusion:
                h = torch.cat([h, torch.zeros(h.shape[0], self.sem_dim, device=h.device)], -1)
            return self.azimuth_head(h)

    sem = count_macs(_Semantic(model).to(device), (1, n_mels, n_time))
    spa = count_macs(_Spatial(model).to(device), (spatial_channels, n_mels, n_time))
    passes = 2 if mirror_tta else 1
    total = sem + passes * spa
    return {
        "params": count_parameters(model),
        "semantic_mmac": sem / 1e6,
        "spatial_mmac": spa / 1e6,
        "single_forward_mmac": (sem + spa) / 1e6,
        "forward_passes": passes,
        "total_inference_mmac": total / 1e6,
    }
