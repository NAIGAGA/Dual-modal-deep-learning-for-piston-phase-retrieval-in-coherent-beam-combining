"""Phase conversion, twin-symmetry diagnostics, and evaluation metrics."""

from __future__ import annotations

from typing import Any

import torch


def wrap_phase(delta: torch.Tensor) -> torch.Tensor:
    """Wrap phase angles into (-pi, pi]."""
    return torch.atan2(torch.sin(delta), torch.cos(delta))


def rel_to_sincos(rel: torch.Tensor) -> torch.Tensor:
    """Relative phases [B, M-1] -> interleaved sin/cos [B, 2*(M-1)]."""
    return torch.stack((rel.sin(), rel.cos()), dim=-1).reshape(rel.shape[0], -1)


def sincos_to_piston(y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Decode interleaved sin/cos [B, 2*(M-1)] -> relative piston phases [B, M-1]."""
    s = y[:, 0::2]
    c = y[:, 1::2]
    r = torch.sqrt(s * s + c * c + eps)
    return torch.atan2(s / r, c / r)


def circular_error(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Element-wise wrapped phase error wrap(pred - true)."""
    return wrap_phase(pred - true)


def circular_rmse(pred: torch.Tensor, true: torch.Tensor) -> float:
    err = circular_error(pred, true)
    return float(torch.sqrt(torch.mean(err * err)).item())


def mean_sample_circular_rmse(pred: torch.Tensor, true: torch.Tensor) -> float:
    """Mean of per-sample circular RMSE across samples (paper Table 1/2 convention)."""
    return float(_per_sample_rmse(circular_error(pred, true)).mean().item())


def circular_mae(pred: torch.Tensor, true: torch.Tensor) -> float:
    return float(torch.mean(torch.abs(circular_error(pred, true))).item())


def phase_coherence(pred: torch.Tensor, true: torch.Tensor) -> float:
    """Mean phasor coherence |mean_m exp(i * (pred_m - true_m))| in [0, 1]."""
    err = circular_error(pred, true)
    return float(torch.abs(torch.exp(1j * err).mean(dim=-1)).mean().item())


def twin_phase(phi_rel: torch.Tensor, n_elements: int) -> torch.Tensor:
    """Center-symmetric twin of relative piston phases.

    Absolute twin: phi'[m] = -phi[M - 1 - m]. Reference element 0 stays fixed.
    """
    if n_elements < 2:
        raise ValueError(f"n_elements must be >= 2, got {n_elements}")
    m_minus_1 = n_elements - 1
    if phi_rel.shape[-1] != m_minus_1:
        raise ValueError(f"expected last dim {m_minus_1}, got {phi_rel.shape[-1]}")
    phi = torch.zeros(*phi_rel.shape[:-1], n_elements, device=phi_rel.device, dtype=phi_rel.dtype)
    phi[..., 1:] = phi_rel
    sigma = torch.arange(n_elements - 1, -1, -1, device=phi_rel.device)
    phi_twin = -phi[..., sigma]
    return phi_twin[..., 1:] - phi_twin[..., 0:1]


def _per_sample_rmse(err: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((err * err).mean(dim=-1))


def twin_aware_rmse(pred: torch.Tensor, true: torch.Tensor, n_elements: int) -> float:
    """Mean per-sample min(RMSE to true, RMSE to twin(true))."""
    twin = twin_phase(true, n_elements)
    rmse_true = _per_sample_rmse(wrap_phase(pred - true))
    rmse_twin = _per_sample_rmse(wrap_phase(pred - twin))
    return float(torch.minimum(rmse_true, rmse_twin).mean().item())


def twin_mode_fraction(pred: torch.Tensor, true: torch.Tensor, n_elements: int) -> float:
    """Fraction of samples closer to twin(true) than to true."""
    twin = twin_phase(true, n_elements)
    rmse_true = _per_sample_rmse(wrap_phase(pred - true))
    rmse_twin = _per_sample_rmse(wrap_phase(pred - twin))
    return float((rmse_twin < rmse_true).float().mean().item())


def compute_metrics(
    pred_phi: torch.Tensor,
    true_phi: torch.Tensor,
    *,
    n_elements: int = 16,
    d_over_r0: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute overall and optional per-turbulence-level phase retrieval metrics."""
    pred_phi = pred_phi.detach().cpu().float()
    true_phi = true_phi.detach().cpu().float()
    summary: dict[str, Any] = {
        "num_samples": int(pred_phi.shape[0]),
        "mean_sample_circular_rmse": mean_sample_circular_rmse(pred_phi, true_phi),
        "circular_rmse": circular_rmse(pred_phi, true_phi),
        "circular_mae": circular_mae(pred_phi, true_phi),
        "twin_aware_rmse": twin_aware_rmse(pred_phi, true_phi, n_elements),
        "twin_mode_fraction": twin_mode_fraction(pred_phi, true_phi, n_elements),
        "phase_coherence": phase_coherence(pred_phi, true_phi),
    }
    if d_over_r0 is not None:
        d_cpu = d_over_r0.detach().cpu().float()
        by_level: dict[str, dict[str, Any]] = {}
        unique_levels = sorted({round(float(x), 4) for x in d_cpu.tolist()})
        for lvl in unique_levels:
            mask = torch.isclose(d_cpu, torch.tensor(lvl, dtype=d_cpu.dtype), atol=1e-4)
            if mask.any():
                p_sub = pred_phi[mask]
                t_sub = true_phi[mask]
                by_level[f"{lvl:g}"] = {
                    "num_samples": int(mask.sum().item()),
                    "mean_sample_circular_rmse": mean_sample_circular_rmse(p_sub, t_sub),
                    "circular_rmse": circular_rmse(p_sub, t_sub),
                    "circular_mae": circular_mae(p_sub, t_sub),
                    "twin_aware_rmse": twin_aware_rmse(p_sub, t_sub, n_elements),
                    "twin_mode_fraction": twin_mode_fraction(p_sub, t_sub, n_elements),
                    "phase_coherence": phase_coherence(p_sub, t_sub),
                }
        summary["by_D_over_r0"] = by_level
    return summary
