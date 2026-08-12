"""Latent heads.

Contract:
    forward(h) -> (z, aux)
        z:   (B, latent_dim)  -- sample to feed the decoder
        aux: dict[str, Tensor] -- regularizer terms / diagnostics

The orchestrator combines aux scalars into the total loss using
configured weights (e.g. `beta` weights aux['kl']).

Diagnostic-only entries (e.g. mu, logvar) should not be returned as
loss-bearing scalars; if a key starts with `_` it is treated as
diagnostic and never weighted into the total loss.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianVAEHead(nn.Module):
    """Standard Gaussian VAE posterior: h -> mu, logvar -> z = mu + sigma*eps.

    Reports KL divergence vs N(0, I) under aux['kl']. Submodule
    construction order (to_mu before to_logvar) is preserved for v1 parity.
    """
    aux_loss_keys = ("kl",)

    def __init__(self, in_dim: int, latent_dim: int):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.to_mu = nn.Linear(in_dim, latent_dim)
        self.to_logvar = nn.Linear(in_dim, latent_dim)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, h):
        mu = self.to_mu(h)
        logvar = self.to_logvar(h)
        z = self.reparameterize(mu, logvar)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()
        aux = {"kl": kl, "_mu": mu, "_logvar": logvar}
        return z, aux


class GMMLatentHead(nn.Module):
    """Gaussian-mixture posterior with K **full-covariance** components.

    Each component's covariance is parameterized via a Cholesky factor
    L_k (lower-triangular with positive diagonal), so Sigma_k = L_k L_k^T.
    The encoder predicts a dense (D, D) matrix per component; the upper
    triangle is masked to zero and the diagonal is passed through softplus
    so it is strictly positive.

    Generative model:
        c    ~ Uniform(K)
        z|c  ~ N(0, I)
    Approximate posterior:
        q(c | x)     = Categorical(pi(x))
        q(z | c, x)  = N(mu_c(x), L_c(x) L_c(x)^T)

    Sampling: Gumbel-softmax over c combined with reparameterized
    per-component z_c = mu_c + L_c @ eps,  eps ~ N(0, I).

    KL regularizer (closed form per component):
        KL(N(mu, L L^T) || N(0, I))
            = 0.5 * (tr(L L^T) + ||mu||^2 - D - log|Sigma|)
            = 0.5 * (sum(L^2) + ||mu||^2 - D - 2 sum(log diag(L)))
    Total regularizer:
        KL = sum_k pi_k * KL_k + sum_k pi_k * (log pi_k + log K)

    aux entries:
        kl       : scalar regularizer (loss-bearing)
        _pi      : (B, K)             component weights         [diagnostic]
        _mu_k    : (B, K, D)          per-component means
        _chol_k  : (B, K, D, D)       per-component Cholesky factors
        _z_k     : (B, K, D)          per-component samples
        _alpha   : (B, K)             Gumbel-softmax mix weights actually used
    """
    aux_loss_keys = ("kl",)

    def __init__(
        self,
        in_dim: int,
        latent_dim: int,
        num_components: int = 7,
        gumbel_tau: float = 1.0,
        eval_hard: bool = False,
        chol_diag_eps: float = 1e-6,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.K = int(num_components)
        self.gumbel_tau = float(gumbel_tau)
        self.eval_hard = bool(eval_hard)
        self.chol_diag_eps = float(chol_diag_eps)

        D = self.latent_dim
        # Construction order: pi -> mu -> chol.
        self.to_pi = nn.Linear(in_dim, self.K)
        self.to_mu = nn.Linear(in_dim, self.K * D)
        self.to_chol = nn.Linear(in_dim, self.K * D * D)

        # Lower-triangular mask, registered as a buffer so it moves with .to(device).
        self.register_buffer("tril_mask", torch.tril(torch.ones(D, D)))

    def _build_chol(self, raw: torch.Tensor) -> torch.Tensor:
        """raw: (B, K, D, D) -> L: (B, K, D, D), lower-tri with positive diagonal."""
        L = raw * self.tril_mask
        diag = torch.diagonal(L, dim1=-2, dim2=-1)
        diag_pos = F.softplus(diag) + self.chol_diag_eps
        # Replace the (potentially negative) raw diagonal with the positive one.
        L = L - torch.diag_embed(diag) + torch.diag_embed(diag_pos)
        return L

    def _gumbel_softmax_weights(self, log_pi: torch.Tensor) -> torch.Tensor:
        if self.training:
            u = torch.rand_like(log_pi).clamp(min=1e-9, max=1.0 - 1e-9)
            gumbel = -torch.log(-torch.log(u))
            logits = (log_pi + gumbel) / self.gumbel_tau
        else:
            logits = log_pi / self.gumbel_tau
        alpha = F.softmax(logits, dim=-1)
        if (not self.training) and self.eval_hard:
            idx = alpha.argmax(dim=-1, keepdim=True)
            hard = torch.zeros_like(alpha).scatter_(-1, idx, 1.0)
            alpha = (hard - alpha).detach() + alpha
        return alpha

    def infer_params(self, h: torch.Tensor) -> dict:
        """h -> mixture parameters, with no sampling.

        Split out from forward() so a caller can hold the mixture fixed and
        draw from it more than once (VAR-SDE resamples per rollout step).
        """
        B = h.shape[0]
        D, K = self.latent_dim, self.K

        log_pi = F.log_softmax(self.to_pi(h), dim=-1)                       # (B, K)
        mu = self.to_mu(h).view(B, K, D)                                    # (B, K, D)
        raw = self.to_chol(h).view(B, K, D, D)                              # (B, K, D, D)
        return {"log_pi": log_pi, "mu": mu, "chol": self._build_chol(raw)}

    def sample(self, params: dict):
        """Draw one z from fixed mixture parameters. Fresh Gumbel + Gaussian noise."""
        log_pi, mu, L = params["log_pi"], params["mu"], params["chol"]
        B, K, D = mu.shape

        # Reparameterized per-component sample: z_k = mu_k + L_k eps_k
        eps = torch.randn(B, K, D, 1, device=mu.device, dtype=mu.dtype)
        z_k = mu + (L @ eps).squeeze(-1)                                    # (B, K, D)

        alpha = self._gumbel_softmax_weights(log_pi)                        # (B, K)
        z = (alpha.unsqueeze(-1) * z_k).sum(dim=1)                          # (B, D)
        return z, z_k, alpha

    def kl_from_params(self, params: dict) -> torch.Tensor:
        log_pi, mu, L = params["log_pi"], params["mu"], params["chol"]
        D = mu.shape[-1]

        # Per-component KL(N(mu_k, L_k L_k^T) || N(0, I))
        diag_L = torch.diagonal(L, dim1=-2, dim2=-1)                        # (B, K, D)
        log_det = 2.0 * torch.log(diag_L).sum(dim=-1)                       # (B, K)
        trace = (L * L).sum(dim=(-2, -1))                                   # (B, K)
        mu_sq = mu.pow(2).sum(dim=-1)                                       # (B, K)
        kl_per_comp = 0.5 * (trace + mu_sq - float(D) - log_det)            # (B, K)

        pi = log_pi.exp()                                                   # (B, K)
        kl_z_given_c = (pi * kl_per_comp).sum(dim=-1)                       # (B,)
        kl_c = (pi * (log_pi + math.log(self.K))).sum(dim=-1)               # (B,)
        return (kl_z_given_c + kl_c).mean()

    def forward(self, h: torch.Tensor):
        params = self.infer_params(h)
        z, z_k, alpha = self.sample(params)

        aux = {
            "kl": self.kl_from_params(params),
            "_pi": params["log_pi"].exp(),
            "_mu_k": params["mu"],
            "_chol_k": params["chol"],
            "_z_k": z_k,
            "_alpha": alpha,
            "_params": params,
        }
        return z, aux
