"""Shared building blocks for the dual-modal phase retrieval models."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def grid_positions(
    n_elements: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Normalized (x, y) coordinates in [-1, 1] for elements 1..M-1 in row-major N x N layout."""
    n = int(round(math.sqrt(n_elements)))
    if n * n != n_elements:
        raise ValueError(f"n_elements={n_elements} is not a perfect square")
    coords = []
    denom = max(n - 1, 1)
    for idx in range(1, n_elements):
        row, col = divmod(idx, n)
        x = 2.0 * col / denom - 1.0
        y = 2.0 * row / denom - 1.0
        coords.append([x, y])
    return torch.tensor(coords, device=device, dtype=dtype)


class ConvBNAct(nn.Sequential):
    """Convolution + BatchNorm2d + optional GELU activation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        act: bool = True,
    ) -> None:
        padding = kernel_size // 2
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if act:
            layers.append(nn.GELU())
        super().__init__(*layers)


class ResBlock(nn.Module):
    """Basic residual block: Conv-BN-GELU-Conv-BN + skip, then GELU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(in_ch, out_ch, stride=stride)
        self.conv2 = ConvBNAct(out_ch, out_ch, act=False)
        if stride != 1 or in_ch != out_ch:
            self.skip = ConvBNAct(in_ch, out_ch, kernel_size=1, stride=stride, act=False)
        else:
            self.skip = nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


def make_stage(in_ch: int, out_ch: int, n_blocks: int, stride: int) -> nn.Sequential:
    blocks = [ResBlock(in_ch, out_ch, stride=stride)]
    for _ in range(n_blocks - 1):
        blocks.append(ResBlock(out_ch, out_ch, stride=1))
    return nn.Sequential(*blocks)


class ResNetEncoder(nn.Module):
    """ResNet image stem + stages + global average pooling."""

    def __init__(
        self,
        in_channels: int,
        widths: tuple[int, ...] = (64, 128, 256),
        blocks_per_stage: tuple[int, ...] = (2, 2, 2),
        stem_stride: int = 2,
    ) -> None:
        super().__init__()
        if len(widths) != len(blocks_per_stage):
            raise ValueError("widths and blocks_per_stage length mismatch")
        c0 = int(widths[0])
        self.stem = nn.Sequential(
            ConvBNAct(in_channels, c0, kernel_size=3, stride=stem_stride),
            ConvBNAct(c0, c0, kernel_size=3, stride=1),
        )
        stages: list[nn.Module] = []
        in_ch = c0
        for i, (out_ch, n_blocks) in enumerate(zip(widths, blocks_per_stage)):
            stride = 1 if i == 0 else 2
            stages.append(make_stage(in_ch, int(out_ch), int(n_blocks), stride=stride))
            in_ch = int(out_ch)
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.feat_dim = in_ch

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.stem(images)
        x = self.stages(x)
        return self.pool(x).flatten(1)


def mlp_head(in_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    """Two-layer GELU MLP regression head."""
    return nn.Sequential(
        nn.Linear(in_dim, in_dim),
        nn.GELU(),
        nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        nn.Linear(in_dim, out_dim),
    )


class PatchEmbed(nn.Module):
    """2D convolutional patch embedding."""

    def __init__(self, in_channels: int, dim: int, patch_size: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class TransformerBlock(nn.Module):
    """Pre-LN self-attention or cross-attention transformer block with 4x GELU FFN."""

    def __init__(self, dim: int, heads: int, dropout: float, cross: bool = False) -> None:
        super().__init__()
        self.cross = cross
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.cross:
            if context is None:
                raise ValueError("context must be provided when cross=True")
            q = self.norm_q(x)
            kv = self.norm_kv(context)
            attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        else:
            q = self.norm_q(x)
            attn_out, _ = self.attn(q, q, q, need_weights=False)
        x = x + attn_out
        x = x + self.ff(self.norm_ff(x))
        return x


class ViTEncoder(nn.Module):
    """Patch ViT encoder producing sequence tokens [B, N_patches, D]."""

    def __init__(
        self,
        in_channels: int,
        *,
        patch_size: int,
        dim: int,
        depth: int,
        heads: int,
        dropout: float,
        max_tokens: int = 256,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(in_channels, dim, patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_tokens, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, dropout, cross=False) for _ in range(depth)]
        )
        self.dim = dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(images)
        n = tokens.shape[1]
        if n > self.pos_embed.shape[1]:
            raise ValueError(f"patch count {n} exceeds pos_embed capacity {self.pos_embed.shape[1]}")
        tokens = tokens + self.pos_embed[:, :n]
        for block in self.blocks:
            tokens = block(tokens)
        return tokens


def relative_phase_to_sincos(cmd: torch.Tensor) -> torch.Tensor:
    """Convert relative phase commands [..., M-1] to concatenated [sin, cos] features."""
    return torch.cat([cmd.sin(), cmd.cos()], dim=-1)


class PhaseMLPEncoder(nn.Module):
    """Map relative phase commands to a feature vector of dimension out_dim."""

    def __init__(
        self,
        n_rel: int,
        out_dim: int,
        hidden: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_rel = int(n_rel)
        self.in_dim = 2 * self.n_rel
        h = int(hidden) if hidden is not None else max(out_dim, self.in_dim)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, h),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(h, out_dim),
            nn.GELU(),
        )

    def forward(self, cmd: torch.Tensor) -> torch.Tensor:
        sc = relative_phase_to_sincos(cmd)
        if sc.shape[-1] != self.in_dim:
            raise ValueError(f"phase feature dim {sc.shape[-1]} != expected {self.in_dim}")
        return self.net(sc)


class ConcatFusion(nn.Module):
    """Late-concatenation fusion MLP for image and phase feature vectors."""

    def __init__(
        self,
        image_dim: int,
        phase_dim: int,
        out_dim: int,
        hidden: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        h = int(hidden) if hidden is not None else max(image_dim + phase_dim, out_dim)
        self.net = nn.Sequential(
            nn.Linear(image_dim + phase_dim, h),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(h, out_dim),
        )

    def forward(self, image_feat: torch.Tensor, phase_feat: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([image_feat, phase_feat], dim=-1))


class BidirectionalFusionBlock(nn.Module):
    """Bidirectional cross-attention block: phase tokens <-> image tokens."""

    def __init__(
        self,
        dim: int,
        heads: int,
        dropout: float = 0.1,
        bidirectional: bool = True,
        use_self_attn: bool = False,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.use_self_attn = use_self_attn

        self.phase_cross_attn = TransformerBlock(dim, heads, dropout, cross=True)
        if bidirectional:
            self.image_cross_attn = TransformerBlock(dim, heads, dropout, cross=True)
        if use_self_attn:
            self.phase_self_attn = TransformerBlock(dim, heads, dropout, cross=False)

    def forward(
        self,
        phase_tokens: torch.Tensor,
        image_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        phase_tokens = self.phase_cross_attn(phase_tokens, image_tokens)
        if self.bidirectional:
            image_tokens = self.image_cross_attn(image_tokens, phase_tokens)
        if self.use_self_attn:
            phase_tokens = self.phase_self_attn(phase_tokens)
        return phase_tokens, image_tokens
