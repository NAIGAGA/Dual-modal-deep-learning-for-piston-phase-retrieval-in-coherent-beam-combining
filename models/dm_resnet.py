"""DM-ResNet: Dual-modal ResNet with late concatenation fusion."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.base import PhaseRegressor
from models.layers import ConcatFusion, PhaseMLPEncoder, ResNetEncoder, mlp_head


class DMResNet(PhaseRegressor):
    """Dual-modal ResNet + PhaseMLP with late concatenation."""

    def __init__(
        self,
        in_channels: int = 1,
        n_elements: int = 16,
        widths: tuple[int, ...] = (128, 256, 512),
        blocks_per_stage: tuple[int, ...] = (1, 1, 1),
        dropout: float = 0.1,
        stem_stride: int = 2,
        phase_hidden: int | None = None,
        fusion_hidden: int | None = None,
    ) -> None:
        super().__init__(in_channels, n_elements)
        self.condition_on_cmd = True
        self.encoder = ResNetEncoder(in_channels, tuple(widths), tuple(blocks_per_stage), stem_stride)
        n_rel = n_elements - 1
        phase_dim = self.encoder.feat_dim
        self.phase_enc = PhaseMLPEncoder(
            n_rel,
            out_dim=phase_dim,
            hidden=phase_hidden,
            dropout=dropout,
        )
        self.fuse = ConcatFusion(
            self.encoder.feat_dim,
            phase_dim,
            out_dim=self.encoder.feat_dim,
            hidden=fusion_hidden,
            dropout=dropout,
        )
        self.head = mlp_head(self.encoder.feat_dim, self.out_dim, dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, images: torch.Tensor, cmd: torch.Tensor | None = None) -> torch.Tensor:
        self.check_input(images)
        b = images.shape[0]
        if cmd is None:
            cmd = torch.zeros(b, self.n_elements - 1, device=images.device, dtype=images.dtype)
        elif cmd.ndim == 3:
            cmd = cmd[:, -1]
        img_f = self.encoder(images)
        ph_f = self.phase_enc(cmd)
        return self.head(self.fuse(img_f, ph_f))
