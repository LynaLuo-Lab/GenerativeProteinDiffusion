"""TrajectoryModel: thin Lightning orchestrator over swappable components.

The encoder, latent head, and decoder are constructed from config dicts
(`{"type": "<registered_name>", **kwargs}`) at __init__ time so the model
can be reloaded from a checkpoint without external factory calls, so the
component cfgs live in `self.hparams`.

Submodule registration order is fixed (encoder -> latent_head -> decoder)
to match v1's parameter-init RNG consumption order. Forward-pass math
exactly mirrors v1 for default components.

Loss weights are stored as flat attributes (`self.beta`, `self.lambda_*`)
so train.py's epoch-ramp callback can mutate them in place, identical to
the legacy code path.
"""
import math
from typing import Optional, Tuple

import torch
import pytorch_lightning as pl

from var_model import losses as L
from var_model.registry import build_encoder, build_latent, build_decoder


class TrajectoryModel(pl.LightningModule):
    def __init__(
        self,
        encoder_cfg: dict,
        latent_cfg: dict,
        decoder_cfg: dict,
        # general
        num_proteins: int = 7,
        point_dim: int = 2,
        future_len: int = 1,
        # box
        box_min=(-1720.0, -1720.0),
        box_max=(1720.0, 1720.0),
        # optimization
        learning_rate: float = 3e-4,
        thermal_noise: float = 0.1,
        # loss weights (mutable from train.py ramp callback)
        beta: float = 0.02,
        lambda_pos: float = 0.3,
        lambda_delta: float = 0.5,
        lambda_repulse: float = 1.0,
        lambda_drift: float = 0.1,
        lambda_vel: float = 0.2,
        lambda_motion: float = 0.2,
        # physics / clipping
        distance: float = 300.0,
        huber_beta: float = 5.0,
        # Distributional delta loss: KL(N(μ_pred, σ_pred²) || N(0, target_std²))
        lambda_gauss: float = 0.0,
        target_delta_std: float = 1.0,
        # Redraw z from the (frozen) posterior at every rollout step.
        per_step_latent: bool = False,
        # teacher forcing
        teacher_forcing_start: float = 0.6,
        teacher_forcing_end: float = 0.0,
        teacher_forcing_epochs: int = 60,
        # LR schedule (warmup + cosine decay to lr * lr_min_ratio).
        use_lr_scheduler: bool = False,
        warmup_pct: float = 0.05,
        lr_min_ratio: float = 0.05,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.N = int(num_proteins)
        self.D = int(point_dim)
        assert self.D == 2, "XY-only (point_dim must be 2)."
        self.future_len = int(future_len)

        # Build components in fixed order. RNG consumed here must match v1
        # init order: frame_encoder -> lstm -> mu -> logvar -> z_to_h -> gru -> out_delta.
        self.encoder = build_encoder(encoder_cfg)
        self.latent_head = build_latent(latent_cfg)
        self.decoder = build_decoder(decoder_cfg)

        # Box buffers (auto device-move).
        self.register_buffer("box_min", torch.tensor(box_min, dtype=torch.float32))
        self.register_buffer("box_max", torch.tensor(box_max, dtype=torch.float32))

        # Hyperparams kept as flat mutable attributes.
        self.learning_rate = float(learning_rate)
        self.thermal_noise = float(thermal_noise)
        self.beta = float(beta)
        self.lambda_pos = float(lambda_pos)
        self.lambda_delta = float(lambda_delta)
        self.lambda_repulse = float(lambda_repulse)
        self.lambda_drift = float(lambda_drift)
        self.lambda_vel = float(lambda_vel)
        self.lambda_motion = float(lambda_motion)
        self.distance = float(distance)
        self.huber_beta = float(huber_beta)
        self.lambda_gauss = float(lambda_gauss)
        self.target_delta_std = float(target_delta_std)
        self.tf_start = float(teacher_forcing_start)
        self.tf_end = float(teacher_forcing_end)
        self.tf_epochs = int(max(1, teacher_forcing_epochs))
        self.per_step_latent = bool(per_step_latent)
        self.use_lr_scheduler = bool(use_lr_scheduler)
        self.warmup_pct = float(warmup_pct)
        self.lr_min_ratio = float(lr_min_ratio)

    # ------- PBC convenience (kept for external callers, e.g. eval rollout) -------
    def apply_pbc(self, x):
        from var_model.pbc import apply_pbc
        return apply_pbc(x, self.box_min, self.box_max)

    # ------- forward / training -------
    def _teacher_forcing_prob(self) -> float:
        if not self.trainer:
            return self.tf_end
        e = max(0, self.current_epoch)
        if e >= self.tf_epochs:
            return self.tf_end
        span = self.tf_start - self.tf_end
        return self.tf_start - span * (e / self.tf_epochs)

    def forward(
        self,
        x_past: torch.Tensor,
        y_gt: Optional[torch.Tensor] = None,
        teacher_forcing_prob: float = 0.0,
    ) -> Tuple[torch.Tensor, dict]:
        # Encoder pulls thermal noise from its own attribute; sync once in case
        # train.py mutated self.thermal_noise on the orchestrator.
        if hasattr(self.encoder, "thermal_noise"):
            self.encoder.thermal_noise = self.thermal_noise

        h = self.encoder(x_past, self.box_min, self.box_max)
        z, aux = self.latent_head(h)
        last_ctx = x_past[:, -1:, :, :]

        kwargs = {}
        sampler = self._z_sampler(aux)
        if sampler is not None:
            kwargs["z_sampler"] = sampler

        y_pred = self.decoder(
            z,
            last_ctx,
            self.box_min,
            self.box_max,
            future_len=self.future_len,
            y_gt=y_gt,
            teacher_forcing_prob=teacher_forcing_prob,
            **kwargs,
        )
        return y_pred, aux

    def _z_sampler(self, aux: dict):
        """Callable drawing a fresh z from the posterior inferred for this window.

        The encoder runs once, so the mixture is frozen for the whole rollout
        and only the Gumbel/Gaussian noise varies between steps. Returns None
        unless per-step sampling is enabled and both the latent head and the
        decoder support it.
        """
        if not self.per_step_latent:
            return None
        params = aux.get("_params")
        if params is None or not hasattr(self.latent_head, "sample"):
            return None
        return lambda: self.latent_head.sample(params)[0]

    # ------- v1-compatible forward returning (y_pred, mu, logvar) -------
    def forward_v1(self, x_past, y_gt=None, teacher_forcing_prob=0.0):
        y_pred, aux = self(x_past, y_gt=y_gt, teacher_forcing_prob=teacher_forcing_prob)
        return y_pred, aux.get("_mu"), aux.get("_logvar")

    # ------- losses -------
    def compute_losses(self, x, y, y_pred, aux):
        x_last = self.apply_pbc(x[:, -1:])
        y = self.apply_pbc(y)

        zero = torch.zeros((), device=y_pred.device)

        pos = L.pos_mse(y, y_pred, self.box_min, self.box_max)
        lmotion = L.delta_motion_loss(x_last, y_pred, y, self.box_min, self.box_max, self.huber_beta)
        ldrift = L.com_drift_loss(x_last, y_pred, self.box_min, self.box_max)
        lgauss = L.delta_gaussian_kl(x_last, y_pred, self.box_min, self.box_max,
                                     target_std=self.target_delta_std)

        # Steric repulsion and velocity continuity are skipped at zero weight,
        # both are pure overhead then, and the SDE variant sets both to zero.
        lrep = (
            L.repulse_loss(y_pred, self.distance, self.box_min, self.box_max)
            if self.lambda_repulse else zero
        )
        lvel = (
            L.velocity_consistency_loss(x, y_pred, self.box_min, self.box_max, self.huber_beta)
            if self.lambda_vel else zero
        )

        # Latent regularizer (KL for Gaussian VAE; 0 if absent).
        kl = aux.get("kl", zero)

        total = (
            self.lambda_pos * pos
            + self.beta * kl
            + self.lambda_delta * lmotion
            + self.lambda_drift * ldrift
            + self.lambda_repulse * lrep
            + self.lambda_vel * lvel
            + self.lambda_gauss * lgauss
        )
        return {
            "total": total,
            "pos_mse": pos,
            "lmotion": lmotion,
            "kl": kl,
            "ldrift": ldrift,
            "lrep": lrep,
            "lvel": lvel,
            "lgauss": lgauss,
        }

    def training_step(self, batch, _):
        x, y = batch
        tfp = self._teacher_forcing_prob()
        y_pred, aux = self(x, y_gt=y, teacher_forcing_prob=tfp)
        ls = self.compute_losses(x, y, y_pred, aux)

        self.log_dict({
            "train_loss": ls["total"],
            "train_pos_mse": ls["pos_mse"],
            "train_lmotion": ls["lmotion"],
            "train_kl": ls["kl"],
            "train_ldrift": ls["ldrift"],
            "train_lgauss": ls["lgauss"],
            "train_lrep": ls["lrep"],
            "train_lvel": ls["lvel"],
            "tf_prob": torch.tensor(tfp, device=self.device),
        }, prog_bar=True, on_epoch=True, on_step=False, batch_size=x.size(0))
        return ls["total"]

    def validation_step(self, batch, _):
        x, y = batch
        y_pred, aux = self(x, y_gt=None, teacher_forcing_prob=0.0)
        ls = self.compute_losses(x, y, y_pred, aux)

        self.log_dict({
            "val_loss": ls["total"],
            "val_pos_mse": ls["pos_mse"],
            "val_lmotion": ls["lmotion"],
            "val_ldrift": ls["ldrift"],
            "val_kl": ls["kl"],
            "val_lgauss": ls["lgauss"],
            "val_lrep": ls["lrep"],
            "val_lvel": ls["lvel"],
        }, prog_bar=True, on_epoch=True, on_step=False, batch_size=x.size(0))
        return ls["total"]

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=0.0)
        if not self.use_lr_scheduler:
            return opt
        # Total training steps from the trainer (estimated_stepping_batches respects
        # accumulate_grad_batches and num_devices). Fall back to a sane default if absent.
        try:
            total_steps = int(self.trainer.estimated_stepping_batches)
        except Exception:
            total_steps = 1
        warmup_steps = max(1, int(self.warmup_pct * total_steps))
        lr_min = self.lr_min_ratio

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            progress = min(1.0, max(0.0, progress))
            return lr_min + (1.0 - lr_min) * 0.5 * (1.0 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "step", "frequency": 1},
        }
