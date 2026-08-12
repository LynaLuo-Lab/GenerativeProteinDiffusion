"""Periodic-boundary helpers. Pure functions, no module state.

Shared by encoder / decoder / losses so PBC math is defined once.
"""
import torch


def apply_pbc(x: torch.Tensor, box_min: torch.Tensor, box_max: torch.Tensor) -> torch.Tensor:
    lower = box_min.to(x.device)
    box = (box_max - box_min).to(x.device)
    return (x - lower) % box + lower


def pbc_diff(a: torch.Tensor, b: torch.Tensor, box_min: torch.Tensor, box_max: torch.Tensor) -> torch.Tensor:
    box = (box_max - box_min).to(a.device)
    d = a - b
    return d - box * torch.round(d / box)


def pbc_pairwise_distance(x: torch.Tensor, box_min: torch.Tensor, box_max: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """x: (B, T, N, 2) -> (B, T, N, N) min-image distances."""
    box = (box_max - box_min).to(x.device)
    diff = x[:, :, :, None, :] - x[:, :, None, :, :]
    diff = diff - box * torch.round(diff / box)
    return torch.sqrt((diff ** 2).sum(dim=-1) + eps)
