"""Models and an exact multiply-accumulate counter.

The competition caps inference at 100 MMAC per audio clip.  The official
baseline docstring calls itself a "network-only baseline, designed for roughly
31 MMAC", so the budget covers network operations and the counter here is
validated against that figure in the tests.
"""

from __future__ import annotations

import torch
from torch import nn

from .baseline_ref import (  # noqa: F401
    DEFAULT_CHANNELS,
    DEFAULT_STRIDES,
    ConvNormActivation,
    DepthwiseSeparableBlock,
    SpatialBaselineCNN,
)


class _AttentionMACs(nn.Module):
    """Scaled dot-product attention whose score/context matmuls are counted."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.h, self.dk = num_heads, d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.extra_macs = 0

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        self.extra_macs = 2 * t * t * d  # scores + context, per sample
        return self.drop(self.proj(out.transpose(1, 2).reshape(b, t, d)))


class ConformerBlock(nn.Module):
    """Macaron feed-forward, self-attention, depthwise conv, feed-forward."""

    def __init__(self, d_model=96, num_heads=4, expansion=2, kernel=15, dropout=0.1):
        super().__init__()
        ff = lambda: nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion, d_model),
            nn.Dropout(dropout),
        )
        self.ff1, self.ff2 = ff(), ff()
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = _AttentionMACs(d_model, num_heads, dropout)
        self.conv_norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, 1)
        self.dw = nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2, groups=d_model)
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, 1)
        self.conv_drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn(self.attn_norm(x))
        y = self.conv_norm(x).transpose(1, 2)
        y = nn.functional.glu(self.pw1(y), dim=1)
        y = self.pw2(nn.functional.silu(self.bn(self.dw(y)))).transpose(1, 2)
        x = x + self.conv_drop(y)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


class SpatialCNN(nn.Module):
    """Baseline trunk with an optional tiny temporal Conformer head (E7).

    With ``conformer_layers == 0`` this is exactly the official architecture:
    the same stem, blocks, pooling, dropout and two linear heads.
    """

    def __init__(
        self,
        *,
        input_channels=5,
        num_classes=8,
        num_azimuths=25,
        channels=DEFAULT_CHANNELS,
        dropout=0.15,
        conformer_layers=0,
        d_model=96,
        num_heads=4,
        conv_kernel=15,
    ):
        super().__init__()
        channels = tuple(int(c) for c in channels)
        self.input_channels, self.conformer_layers = int(input_channels), int(conformer_layers)
        self.stem = ConvNormActivation(input_channels, channels[0], kernel_size=3, stride=(2, 2))
        self.blocks = nn.Sequential(
            *[
                DepthwiseSeparableBlock(i, o, s)
                for i, o, s in zip(channels[:-1], channels[1:], DEFAULT_STRIDES)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        if self.conformer_layers > 0:
            self.project = nn.Linear(channels[-1], d_model)
            self.conformer = nn.Sequential(
                *[
                    ConformerBlock(d_model, num_heads, kernel=conv_kernel)
                    for _ in range(self.conformer_layers)
                ]
            )
            head_dim = d_model
        else:
            self.pool = nn.AdaptiveAvgPool2d(1)
            head_dim = channels[-1]
        self.sound_head = nn.Linear(head_dim, num_classes)
        self.azimuth_head = nn.Linear(head_dim, num_azimuths)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected [B, {self.input_channels}, mel, time], got {tuple(x.shape)}"
            )
        h = self.blocks(self.stem(x))
        if self.conformer_layers > 0:
            h = h.mean(dim=2).transpose(1, 2)  # frequency pooling -> [B, T, C]
            h = self.conformer(self.project(h)).mean(dim=1)
        else:
            h = self.pool(h).flatten(1)
        h = self.dropout(h)
        return self.sound_head(h), self.azimuth_head(h)


@torch.no_grad()
def count_macs(model: nn.Module, input_shape) -> int:
    """Exact MAC count for one clip: conv, linear, and attention matmuls."""
    total = 0
    handles = []

    def conv_hook(module, inputs, output):
        nonlocal total
        out_elements = output.numel() / output.shape[0]
        kernel = 1
        for k in module.kernel_size:
            kernel *= k
        total += int(out_elements * (module.in_channels / module.groups) * kernel)

    def linear_hook(module, inputs, output):
        nonlocal total
        total += int(output.numel() / output.shape[0] * module.in_features)

    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    model(torch.zeros(1, *input_shape, device=next(model.parameters()).device))
    for h in handles:
        h.remove()
    total += sum(m.extra_macs for m in model.modules() if isinstance(m, _AttentionMACs))
    model.train(was_training)
    return total


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
