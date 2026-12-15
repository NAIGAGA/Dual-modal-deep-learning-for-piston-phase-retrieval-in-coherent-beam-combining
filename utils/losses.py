"""Loss functions for piston phase regression."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

from utils.metrics import rel_to_sincos, sincos_to_piston, twin_phase


def mse_sincos(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error on interleaved sin/cos targets."""
    return F.mse_loss(pred, target)


def twin_aware_mse_sincos(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    n_elements: int,
) -> torch.Tensor:
    """Per-sample minimum MSE to true or center-symmetric twin sin/cos target."""
    phi = sincos_to_piston(target)
    twin = rel_to_sincos(twin_phase(phi, n_elements))
    l_true = (pred - target).pow(2).mean(dim=-1)
    l_twin = (pred - twin).pow(2).mean(dim=-1)
    return torch.minimum(l_true, l_twin).mean()


class TwinAwareMSE:
    """Callable twin-aware sin/cos MSE loss."""

    def __init__(self, n_elements: int = 16) -> None:
        if n_elements < 2:
            raise ValueError(f"n_elements must be >= 2, got {n_elements}")
        self.n_elements = int(n_elements)

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return twin_aware_mse_sincos(pred, target, n_elements=self.n_elements)


def build_loss(name: str, *, n_elements: int = 16) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build loss function by name ('mse_sincos_twin' or 'mse_sincos')."""
    if name == "mse_sincos":
        return mse_sincos
    if name == "mse_sincos_twin":
        return TwinAwareMSE(n_elements)
    raise ValueError(f"Unknown loss {name!r}; expected 'mse_sincos_twin' or 'mse_sincos'")
