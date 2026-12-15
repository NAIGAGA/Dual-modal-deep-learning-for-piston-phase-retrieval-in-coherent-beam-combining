"""Abstract base class for dual-modal piston phase regressors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from utils.metrics import sincos_to_piston


class PhaseRegressor(nn.Module, ABC):
    """Map focal-plane intensity and phase command to relative piston sin/cos.

    Input:
        images: [B, K, H, W] focal-plane intensity frames
        cmd:    [B, M-1] known relative piston commands in radians
    Output:
        y:      [B, 2*(M-1)] interleaved [sin(phi_1), cos(phi_1), ...]
    """

    def __init__(self, in_channels: int = 1, n_elements: int = 16) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if n_elements < 2:
            raise ValueError(f"n_elements must be >= 2, got {n_elements}")
        self.in_channels = int(in_channels)
        self.n_elements = int(n_elements)
        self.out_dim = 2 * (self.n_elements - 1)

    @abstractmethod
    def forward(self, images: torch.Tensor, cmd: torch.Tensor | None = None) -> torch.Tensor:
        """Return interleaved sin/cos predictions of shape [B, 2*(M-1)]."""

    @torch.no_grad()
    def predict_phase(self, images: torch.Tensor, cmd: torch.Tensor | None = None) -> torch.Tensor:
        """Decode network sin/cos predictions to wrapped relative piston [B, M-1] in [-pi, pi]."""
        y = self.forward(images, cmd)
        return sincos_to_piston(y)

    def check_input(self, images: torch.Tensor) -> None:
        if images.ndim != 4:
            raise ValueError(f"expected images shape [B, K, H, W], got {tuple(images.shape)}")
        if images.shape[1] != self.in_channels:
            raise ValueError(
                f"expected K={self.in_channels} channels, got {images.shape[1]}"
            )
