"""Trajectory loss terms.

Pure functions of (positions, ground truth, box). The orchestrator
weights and sums them. To swap a loss, write a new function and update
the orchestrator's `compute_losses` (or extend it to read a configurable
list of loss names).

Math is preserved verbatim from legacy v1.
"""
import torch
import torch.nn.functional as F

from var_model.pbc import pbc_diff


def pos_mse(y, y_pred, box_min, box_max):
    diff = pbc_diff(y_pred, y, box_min, box_max)
    return (diff ** 2).mean()


def repulse_loss(y_pred, distance, box_min, box_max):
    B, H, N, _ = y_pred.shape
    box = (box_max - box_min).to(y_pred.device)

    diff = y_pred[:, :, :, None, :] - y_pred[:, :, None, :, :]
    diff = diff - box * torch.round(diff / box)

    dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-12)

    tri = torch.triu(torch.ones(N, N, device=y_pred.device), diagonal=1).view(1, 1, N, N)
    barrier = torch.clamp(distance - dist, min=0.0)
    norm = tri.sum() * B * H + 1e-12
    return (barrier ** 2 * tri).sum() / norm


def com_drift_loss(x_last, y_pred, box_min, box_max):
    com_last = x_last.mean(dim=2)
    com_pred = y_pred.mean(dim=2)
    return pbc_diff(com_pred, com_last, box_min, box_max).pow(2).mean()


def delta_motion_loss(x_last, y_pred, y_true, box_min, box_max, huber_beta):
    prev_true = torch.cat([x_last, y_true[:, :-1]], dim=1)
    delta_true = pbc_diff(y_true, prev_true, box_min, box_max)

    prev_pred = torch.cat([x_last, y_pred[:, :-1]], dim=1)
    delta_pred = pbc_diff(y_pred, prev_pred, box_min, box_max)

    return F.huber_loss(delta_pred, delta_true, delta=huber_beta)


def delta_gaussian_kl(x_last, y_pred, box_min, box_max,
                      target_std, target_mean=0.0, eps=1e-8):
    """KL(N(μ_pred, σ_pred²) || N(target_mean, target_std²)) per axis, averaged.

    The empirical mean and variance are estimated over the predicted-delta
    population, flattened across (batch, future_len, particles), per axis.
    Penalizes the model for producing deltas whose first two moments
    deviate from the target Gaussian (σ_target = std of GT deltas in
    whatever coordinate system the inputs are in). Catches "predict tiny
    constant velocity" pathologies that pointwise losses miss.

    Closed form: KL = log(s0/s) + (s^2 + (mu - mu0)^2) / (2 s0^2) - 1/2
    """
    import torch as _t
    prev_pred = _t.cat([x_last, y_pred[:, :-1]], dim=1)
    delta = pbc_diff(y_pred, prev_pred, box_min, box_max)        # (B, T, N, D)
    flat = delta.reshape(-1, delta.shape[-1])                    # (..., D)

    mu = flat.mean(dim=0)
    var = flat.var(dim=0, unbiased=False).clamp_min(eps)
    std = var.sqrt()

    tgt_std = _t.as_tensor(target_std, device=flat.device, dtype=flat.dtype)
    tgt_var = tgt_std.pow(2).clamp_min(eps)
    tgt_mean = _t.as_tensor(target_mean, device=flat.device, dtype=flat.dtype)

    kl = _t.log(tgt_std / std) + (var + (mu - tgt_mean) ** 2) / (2.0 * tgt_var) - 0.5
    return kl.mean()


def velocity_consistency_loss(x_past, y_pred, box_min, box_max, huber_beta):
    if x_past.shape[1] < 2:
        return torch.tensor(0.0, device=x_past.device)
    v_past = pbc_diff(x_past[:, -1:], x_past[:, -2:-1], box_min, box_max)
    x_last = x_past[:, -1:]
    v_pred = pbc_diff(y_pred[:, :1], x_last, box_min, box_max)
    return F.huber_loss(v_pred, v_past, delta=huber_beta)
