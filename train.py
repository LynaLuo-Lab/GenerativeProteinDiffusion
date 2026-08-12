# train.py
"""Train a TrajectoryModel on the protein trajectory CSV.

Selects the model variant via --model-type (default `var`, which is
bit-perfect with the legacy `model_cnn_ar.ProteinTrajectoryVAE`). Loss-weight
ramps are applied via a Lightning callback that mutates flat attributes on
the model.
"""
import argparse
import os
import shutil

import numpy as np
import torch
import pytorch_lightning as pl

# Allow numpy scalars in checkpoints reloaded by Lightning's lr_find under
# weights_only=True (PyTorch 2.6+ default).
try:
    torch.serialization.add_safe_globals([
        np._core.multiarray.scalar,
        np.dtype,
        np.float32,
        np.float64,
    ])
except Exception:
    pass
from pytorch_lightning.callbacks import (
    Callback,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.tuner import Tuner
from torch.utils.data import DataLoader, Subset

from dataset import ProteinTrajectoryDataset
from var_model import build_model, list_models
from var_model.callbacks import GradWeightTracker, PerLossGradAttribution


# ------- defaults -------
DATA_PATH = "data/unwrapped_output1.csv"
PAST_LEN = 10
FUTURE_LEN = 1
BATCH = 16
MAX_EPOCHS = 100

BOX_MIN = (-1720.0, -1720.0)
BOX_MAX = (1720.0, 1720.0)

CHECKPOINT_ROOT = "checkpoints"
OUT_ROOT = "outputs"


def ramp(e, e0, e1, v0, v1):
    if e <= e0:
        return float(v0)
    if e >= e1:
        return float(v1)
    t = (e - e0) / max(1e-6, (e1 - e0))
    return float(v0 + t * (v1 - v0))


class PrintEpochMetrics(Callback):
    def on_validation_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics

        def g(k):
            v = m.get(k, None)
            return float(v.detach().cpu()) if v is not None else None

        print(
            "[EPOCH]",
            "ep", trainer.current_epoch,
            "train_loss", g("train_loss"),
            "val_loss", g("val_loss"),
            "val_pos_mse", g("val_pos_mse"),
            "val_lmotion", g("val_lmotion"),
            "tf", g("tf_prob"),
        )


class LossWeightRamp(Callback):
    """Anneals the loss weights so reconstruction is established first.

    `ramp_beta=False` skips the beta schedule entirely, leaving whatever
    initial beta the model was constructed with. Used for KL-free runs.

    A term whose weight is zero at construction stays zero: var_sde drops
    repulsion and velocity continuity by definition, and a schedule that
    fired regardless would quietly put them back.
    """
    def __init__(self, ramp_beta: bool = True):
        super().__init__()
        self.ramp_beta = bool(ramp_beta)
        self._enabled = None

    def on_train_start(self, trainer, pl_module):
        self._enabled = {
            name: getattr(pl_module, name) != 0.0
            for name in ("lambda_repulse", "lambda_vel")
        }

    def on_train_epoch_start(self, trainer, pl_module):
        e = trainer.current_epoch
        pl_module.lambda_delta   = ramp(e, 0, 60, 1.0, 1.2)
        if self.ramp_beta:
            pl_module.beta       = ramp(e, 50, 200, 0.01, 0.03)
        pl_module.lambda_pos     = ramp(e, 0, 150, 0.3, 0.5)
        pl_module.lambda_drift   = ramp(e, 100, 200, 0.005, 0.02)
        if (self._enabled or {}).get("lambda_repulse"):
            pl_module.lambda_repulse = ramp(e, 20, 150, 0.1, 0.4)
        if (self._enabled or {}).get("lambda_vel"):
            pl_module.lambda_vel     = ramp(e, 0, 80, 0.05, 0.1)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-type", default="var",
                   help=f"One of: {list_models()} (queried at runtime)")
    p.add_argument("--data-path", default=DATA_PATH)
    p.add_argument("--past-len", type=int, default=PAST_LEN)
    p.add_argument("--future-len", type=int, default=FUTURE_LEN)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    p.add_argument("--no-kl", action="store_true",
                   help="Set beta=0 and disable beta ramp; latent is unregularized.")
    p.add_argument("--run-tag", default=None,
                   help="Optional suffix on output dirs (checkpoints/<model_type>_<tag>).")
    p.add_argument("--track-grads", action="store_true",
                   help="Log per-module weight & grad L2 norms each epoch, and "
                        "per-loss × per-module grad attribution every "
                        "--attr-every epochs. Writes CSVs into the run's out_dir.")
    p.add_argument("--attr-every", type=int, default=5,
                   help="Epoch interval for per-loss grad attribution.")
    p.add_argument("--normalize", default="z_norm", choices=("none", "z_norm"),
                   help="Dataset normalization scheme.")
    p.add_argument("--balance-grads", action="store_true",
                   help="Calibrate λ for pos/lmotion/ldrift so each loss "
                        "produces equal-norm gradients on a single batch, "
                        "then freeze the loss-weight ramp.")
    p.add_argument("--lr-find", action="store_true",
                   help="Run Lightning's Tuner.lr_find before training and "
                        "use the suggested LR as the starting (max) LR.")
    p.add_argument("--no-clip", action="store_true",
                   help="Disable per-step delta clamping in the decoder "
                        "(set delta_clip = inf).")
    p.add_argument("--ckpt-every", type=int, default=5,
                   help="Save a checkpoint every N epochs (no monitor; "
                        "post-hoc α-selection picks the best).")
    p.add_argument("--alpha-rollout", type=int, default=2000,
                   help="AR steps used by the post-hoc α-selection rollout.")
    return p.parse_args()


def _module_grad_l2(module) -> float:
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum().item())
    return total ** 0.5


def _grad_balanced_weights(model, batch) -> dict:
    """Per-loss whole-model grad L2 on one batch -> λ_i = 1 / grad_norm_i."""
    import torch as _t
    x, y = batch
    x = x.to(model.device); y = y.to(model.device)
    model.train()

    # Snapshot the current loss-weight scalars for restoration.
    keys_to_restore = ("lambda_pos", "lambda_delta", "lambda_drift", "beta")
    saved = {k: getattr(model, k) for k in keys_to_restore}

    grads = {}
    # Pre-trainer; use the configured starting tf prob directly.
    tfp = float(model.tf_start)
    for term in ("pos_mse", "lmotion", "ldrift", "lgauss", "kl"):
        model.zero_grad(set_to_none=True)
        y_pred, aux = model(x, y_gt=y, teacher_forcing_prob=tfp)
        ls = model.compute_losses(x, y, y_pred, aux)
        lt = ls[term]
        if not isinstance(lt, _t.Tensor) or not lt.requires_grad:
            grads[term] = 0.0
            continue
        lt.backward()
        grads[term] = _module_grad_l2(model)

    model.zero_grad(set_to_none=True)
    for k, v in saved.items():
        setattr(model, k, v)
    return grads


def _msd_pbc(traj: np.ndarray, max_lag: int, box_size: np.ndarray) -> np.ndarray:
    out = np.zeros(max_lag, dtype=np.float64)
    for tau in range(1, max_lag + 1):
        d = traj[tau:] - traj[:-tau]
        d = d - box_size * np.round(d / box_size)
        out[tau - 1] = (d ** 2).sum(-1).mean()
    return out


def _fit_alpha(taus: np.ndarray, vals: np.ndarray, lo: int, hi: int):
    mask = (taus >= lo) & (taus <= hi) & (vals > 0)
    if mask.sum() < 4:
        return float("nan"), float("nan")
    A = np.vstack([np.log(taus[mask]), np.ones(mask.sum())]).T
    sol, *_ = np.linalg.lstsq(A, np.log(vals[mask]), rcond=None)
    return float(sol[0]), float(np.exp(sol[1]))


def _select_best_alpha_ckpt(ckpt_dir: str, model_type: str, normalize_mode,
                            rollout_steps: int, data_path: str, past_len: int):
    """Roll out each saved ckpt, fit MSD slope, return ckpt with α closest to 1.0."""
    import glob
    import torch as _t
    from var_model.trajectory_model import TrajectoryModel

    paths = sorted(glob.glob(os.path.join(ckpt_dir, "ep*.ckpt")))
    if not paths:
        return None

    # Build a (z-normed) reference dataset once.
    ds = ProteinTrajectoryDataset(data_path, sequence_length=past_len,
                                  lookahead=1, stride=1, normalize=normalize_mode)
    gt_input = _t.from_numpy(ds.data[:past_len]).float().unsqueeze(0)

    pm = ds.pos_mean_raw.astype(np.float64)
    ps = ds.pos_std_raw.astype(np.float64)
    box = np.array([3440.0, 3440.0])  # raw-world periodic-box width

    results = []
    for p in paths:
        try:
            try:
                mdl = TrajectoryModel.load_from_checkpoint(
                    p, map_location="cpu", weights_only=False
                ).eval()
            except TypeError:
                mdl = TrajectoryModel.load_from_checkpoint(
                    p, map_location="cpu"
                ).eval()
        except Exception as ex:
            print(f"  [skip] {os.path.basename(p)}: {ex}")
            continue
        ctx = mdl.apply_pbc(gt_input)
        pred_norm = np.zeros((rollout_steps, 7, 2), dtype=np.float64)
        with _t.no_grad():
            for t in range(rollout_steps):
                y, _ = mdl(ctx, y_gt=None, teacher_forcing_prob=0.0)
                pred_norm[t] = y.squeeze(0).squeeze(0).numpy()
                ctx = _t.cat([ctx[:, 1:], y], dim=1)
        # Un-normalize and compute MSD slope on a stable mid-τ window.
        pred_raw = pred_norm * ps + pm if normalize_mode == "z_norm" else pred_norm
        max_tau = rollout_steps // 4
        msd = _msd_pbc(pred_raw, max_tau, box)
        taus = np.arange(1, max_tau + 1)
        alpha, _K = _fit_alpha(taus, msd, lo=10, hi=max_tau)
        dist = abs(alpha - 1.0) if not np.isnan(alpha) else float("inf")
        print(f"  {os.path.basename(p):>22s}  α={alpha:7.4f}  |α-1|={dist:.4f}")
        results.append((p, alpha, dist))

    if not results:
        return None
    results.sort(key=lambda r: r[2])
    return results[0]


def main():
    args = parse_args()

    norm_mode = None if args.normalize == "none" else args.normalize
    full = ProteinTrajectoryDataset(
        args.data_path,
        sequence_length=args.past_len,
        lookahead=args.future_len,
        stride=1,
        normalize=norm_mode,
    )
    n = len(full)
    ntr = int(0.8 * n)

    train_ds = Subset(full, range(ntr))
    val_ds = Subset(full, range(ntr, n))

    # Sequential, no shuffle (matches v1).
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    val_ld = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    # Translate physical config to whatever space the dataset is in.
    DELTA_CLIP_RAW = float("inf") if args.no_clip else 10.0
    D_MIN_RAW = 300.0                      # PIEZO homotrimer radius, Angstrom
    if norm_mode == "z_norm":
        # Box and clip live in normalized coordinates.
        pm = full.pos_mean_raw.astype("float64")
        ps = full.pos_std_raw.astype("float64")
        box_min_used = ((np.asarray(BOX_MIN) - pm) / ps).astype("float32").tolist()
        box_max_used = ((np.asarray(BOX_MAX) - pm) / ps).astype("float32").tolist()
        # delta_clip in raw world units -> normalized
        delta_clip_used = (
            float("inf") if args.no_clip else float(DELTA_CLIP_RAW / ps.mean())
        )
        # output_scale: decoder predicts unit-scale values, divide by this to get
        # the small normalized-delta scale. 1 / delta_std_in_norm_space.
        delta_std_norm = float(full.delta_std_raw.mean() / ps.mean())
        output_scale_used = float(1.0 / delta_std_norm)
        thermal_noise_used = float(0.02 / ps.mean())
        target_delta_std_used = delta_std_norm   # Gaussian-KL target σ in z-norm space
        # The steric barrier is a length too. Left in raw Angstrom it sits far
        # outside a coordinate range of order 1, so every pair is in violation
        # by ~d_min and the term saturates into a large constant.
        distance_used = float(D_MIN_RAW / ps.mean())
        print(f"[train] z-norm: box={box_min_used}..{box_max_used}  "
              f"delta_clip={delta_clip_used:.6f}  "
              f"output_scale={output_scale_used:.2f}  "
              f"thermal_noise={thermal_noise_used:.6f}  "
              f"d_min={distance_used:.6f}")
    else:
        box_min_used = BOX_MIN; box_max_used = BOX_MAX
        delta_clip_used = DELTA_CLIP_RAW
        output_scale_used = 1.0
        thermal_noise_used = 0.02
        target_delta_std_used = float(full.delta_std_raw.mean())
        distance_used = D_MIN_RAW

    # Model overrides reproduce the legacy train.py constructor call exactly.
    model_overrides = dict(
        future_len=args.future_len,
        learning_rate=1e-4,
        box_min=box_min_used,
        box_max=box_max_used,
        thermal_noise=thermal_noise_used,
        lambda_drift=0.3,
        distance=distance_used,
        grid_size=128,
        sigma_px=1.5,
        kernel_size=7,
        jitter=0.0,
        huber_beta=5.0,
        delta_clip=delta_clip_used,
        teacher_forcing_start=0.6,
        teacher_forcing_end=0.2,
        teacher_forcing_epochs=120,
        use_lr_scheduler=True,
        warmup_pct=0.05,
        lr_min_ratio=0.05,
        target_delta_std=target_delta_std_used,
        lambda_gauss=0.0,  # off unless --balance-grads turns it on
    )
    if args.no_kl:
        model_overrides["beta"] = 0.0
    if args.model_type in ("var_sde", "v4_cnn_gmm_mlp"):
        model_overrides["output_scale"] = output_scale_used
    model = build_model(args.model_type, **model_overrides)

    # Grad-balanced loss weights: one batch -> per-loss whole-model grad L2 -> λ = 1/g.
    if args.balance_grads:
        diag_batch = next(iter(train_ld))
        grads = _grad_balanced_weights(model, diag_batch)
        print("[balance-grads] per-loss whole-model grad L2 on first batch:")
        for k, v in grads.items():
            print(f"   {k:>10s} = {v:.4e}")
        # Use λ = 1 / grad_norm so each weighted loss contributes the same gradient.
        weights = {k: (1.0 / v if v > 0 else 0.0) for k, v in grads.items()}
        print("[balance-grads] λ:")
        for k, v in weights.items():
            print(f"   λ_{k:<8} = {v:.6e}")
        # Apply.
        model.lambda_pos    = weights["pos_mse"]
        model.lambda_delta  = weights["lmotion"]
        model.lambda_drift  = weights["ldrift"]
        model.lambda_gauss  = weights["lgauss"]
        if not args.no_kl:
            model.beta = weights["kl"]

    run_dir = args.model_type if not args.run_tag else f"{args.model_type}_{args.run_tag}"
    ckpt_dir = os.path.join(CHECKPOINT_ROOT, run_dir)
    out_dir = os.path.join(OUT_ROOT, run_dir)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    # No EarlyStopping. Save every N epochs (save_top_k=-1 keeps them all);
    # the post-hoc α-selection pass below picks the best.
    ckpt = ModelCheckpoint(
        dirpath=ckpt_dir,
        every_n_epochs=int(args.ckpt_every),
        save_top_k=-1,
        save_last=True,
        filename="ep{epoch:03d}",
        auto_insert_metric_name=False,
    )
    lrmon = LearningRateMonitor(logging_interval="step")

    callbacks = [ckpt, lrmon, PrintEpochMetrics()]
    if not args.balance_grads:
        callbacks.append(LossWeightRamp(ramp_beta=not args.no_kl))
    if args.track_grads:
        callbacks.append(GradWeightTracker(csv_dir=out_dir))
        callbacks.append(PerLossGradAttribution(every_n_epochs=args.attr_every,
                                                csv_dir=out_dir))

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        callbacks=callbacks,
        gradient_clip_val=0.5,
        log_every_n_steps=25,
    )

    # ---- LR finder (Lightning Tuner) ----
    if args.lr_find:
        # The scheduler reads self.learning_rate at configure_optimizers time, so
        # updating it after lr_find is enough to set lr_max for the cosine schedule.
        prev_use_sched = model.use_lr_scheduler
        model.use_lr_scheduler = False
        try:
            tuner = Tuner(trainer)
            res = tuner.lr_find(model, train_ld, val_ld,
                                num_training=100, min_lr=1e-7, max_lr=1.0)
            new_lr = res.suggestion()
            print(f"[lr_find] suggested LR = {new_lr}")
            if new_lr is not None and new_lr > 0:
                model.learning_rate = float(new_lr)
        finally:
            model.use_lr_scheduler = prev_use_sched

    trainer.fit(model, train_ld, val_ld)

    # ---- Post-hoc α-best checkpoint selection ----
    print("\n[α-select] computing rollout diffusion exponent for each saved ckpt ...")
    best = _select_best_alpha_ckpt(
        ckpt_dir=ckpt_dir,
        model_type=args.model_type,
        normalize_mode=norm_mode,
        rollout_steps=int(args.alpha_rollout),
        data_path=args.data_path,
        past_len=args.past_len,
    )
    if best is None:
        print("[α-select] no usable ckpts found")
    else:
        path, alpha, fit_dist = best
        print(f"[α-select] best ckpt by α-closeness-to-1: {path}  α={alpha:.4f}  |α-1|={fit_dist:.4f}")
        best_out = os.path.join(out_dir, "best.ckpt")
        shutil.copy(path, best_out)
        print("[train] best ->", best_out)


if __name__ == "__main__":
    main()
