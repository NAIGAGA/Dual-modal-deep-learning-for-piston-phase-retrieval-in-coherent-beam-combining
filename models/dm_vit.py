"""DM-ViT: Dual-modal Vision Transformer with late concatenation fusion."""

from __future__ import annotations

import torch

from models.base import PhaseRegressor
from models.layers import ConcatFusion, PhaseMLPEncoder, ViTEncoder, mlp_head


class DMViT(PhaseRegressor):
    """Dual-modal ViT + PhaseMLP with late concatenation."""

    def __init__(
        self,
        in_channels: int = 1,
        n_elements: int = 16,
        *,
        patch_size: int = 16,
        dim: int = 128,
        depth: int = 4,
        heads: int = 8,
        dropout: float = 0.1,
        fusion_hidden: int | None = None,
    ) -> None:
        super().__init__(in_channels, n_elements)
        self.condition_on_cmd = True
        self.encoder = ViTEncoder(
            in_channels,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            dropout=dropout,
        )
        self.phase_enc = PhaseMLPEncoder(n_elements - 1, out_dim=dim, dropout=dropout)
        self.fuse = ConcatFusion(dim, dim, out_dim=dim, hidden=fusion_hidden, dropout=dropout)
        self.head = mlp_head(dim, self.out_dim, dropout)

    def forward(self, images: torch.Tensor, cmd: torch.Tensor | None = None) -> torch.Tensor:
        self.check_input(images)
        b = images.shape[0]
        if cmd is None:
            cmd = torch.zeros(b, self.n_elements - 1, device=images.device, dtype=images.dtype)
        elif cmd.ndim == 3:
            cmd = cmd[:, -1]
        img_f = self.encoder(images).mean(dim=1)
        ph_f = self.phase_enc(cmd)
        return self.head(self.fuse(img_f, ph_f))
