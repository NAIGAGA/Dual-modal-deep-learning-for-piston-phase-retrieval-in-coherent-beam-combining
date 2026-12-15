"""BCA-ViT: Bidirectional Cross-Attention Vision Transformer for dual-modal phase retrieval."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.base import PhaseRegressor
from models.layers import (
    BidirectionalFusionBlock,
    PhaseMLPEncoder,
    TransformerBlock,
    ViTEncoder,
    grid_positions,
)


class BCAViT(PhaseRegressor):
    """ViT encoder + PhaseMLP + Bidirectional Stacked Cross-Attention + Phase Decoder."""

    def __init__(
        self,
        in_channels: int = 1,
        n_elements: int = 16,
        *,
        patch_size: int = 16,
        dim: int = 128,
        depth: int = 4,
        heads: int = 8,
        fusion_depth: int = 3,
        fusion_bidirectional: bool = True,
        fusion_self_attn: bool = False,
        decoder_depth: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(in_channels, n_elements)
        self.condition_on_cmd = True
        self.dim = dim
        self.fusion_depth = fusion_depth

        self.encoder = ViTEncoder(
            in_channels,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            dropout=dropout,
        )
        self.phase_enc = PhaseMLPEncoder(n_elements - 1, out_dim=dim, dropout=dropout)

        pos = grid_positions(n_elements, device="cpu", dtype=torch.float32)
        self.register_buffer("element_pos", pos, persistent=False)
        self.pos_mlp = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))

        self.fusion_layers = nn.ModuleList(
            [
                BidirectionalFusionBlock(
                    dim,
                    heads,
                    dropout,
                    bidirectional=fusion_bidirectional,
                    use_self_attn=fusion_self_attn,
                )
                for _ in range(fusion_depth)
            ]
        )

        n_q = self.out_dim // 2
        self.query_embed = nn.Parameter(torch.zeros(1, n_q, dim))
        nn.init.trunc_normal_(self.query_embed, std=0.02)
        self.decoder = nn.ModuleList(
            [TransformerBlock(dim, heads, dropout, cross=True) for _ in range(decoder_depth)]
        )
        self.head = nn.Linear(dim, 2)

    def forward(self, images: torch.Tensor, cmd: torch.Tensor | None = None) -> torch.Tensor:
        self.check_input(images)
        b = images.shape[0]
        if cmd is None:
            cmd = torch.zeros(b, self.n_elements - 1, device=images.device, dtype=images.dtype)
        elif cmd.ndim == 3:
            cmd = cmd[:, -1]

        img_tokens = self.encoder(images)

        phase_feat = self.phase_enc(cmd)
        pos_embed = self.pos_mlp(self.element_pos.to(device=images.device, dtype=images.dtype))
        phase_tokens = phase_feat.unsqueeze(1) + pos_embed.unsqueeze(0)

        for fusion in self.fusion_layers:
            phase_tokens, img_tokens = fusion(phase_tokens, img_tokens)

        queries = self.query_embed.expand(b, -1, -1) + pos_embed.unsqueeze(0)
        for block in self.decoder:
            queries = block(queries, phase_tokens)

        out = self.head(queries)
        sin_c = out[..., 0]
        cos_c = out[..., 1]
        return torch.stack([sin_c, cos_c], dim=-1).reshape(b, -1)
