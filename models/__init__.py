"""Registry and builder for the three dual-modal phase retrieval models."""

from __future__ import annotations

from typing import Any

from models.base import PhaseRegressor
from models.bca_vit import BCAViT
from models.dm_resnet import DMResNet
from models.dm_vit import DMViT

MODEL_REGISTRY: dict[str, type[PhaseRegressor]] = {
    "bca_vit": BCAViT,
    "dm_vit": DMViT,
    "dm_resnet": DMResNet,
}


def build_model(
    model_cfg: dict[str, Any],
    *,
    in_channels: int = 1,
    n_elements: int = 16,
) -> PhaseRegressor:
    """Instantiate one of {bca_vit, dm_vit, dm_resnet} from a config dict."""
    cfg = dict(model_cfg)
    model_type = cfg.pop("type")
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model type {model_type!r}; choose from {sorted(MODEL_REGISTRY)}")
    cls = MODEL_REGISTRY[model_type]
    return cls(in_channels=in_channels, n_elements=n_elements, **cfg)


__all__ = ["PhaseRegressor", "BCAViT", "DMViT", "DMResNet", "MODEL_REGISTRY", "build_model"]
