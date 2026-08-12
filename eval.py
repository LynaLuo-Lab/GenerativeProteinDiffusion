# eval.py
"""Autoregressive rollout from a trained TrajectoryModel checkpoint.

Loads the checkpoint via the registered model factory (so encoder / latent /
decoder identities round-trip via hparams). For legacy `ProteinTrajectoryVAE`
checkpoints, the state-dict keys are remapped onto the new orchestrator
layout, with the same numerics and the same outputs.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from dataset import ProteinTrajectoryDataset
from var_model import build_model
from var_model.legacy_state_dict import looks_legacy, remap_legacy_state_dict


CSV_PATH = "data/unwrapped_output1.csv"
CKPT_PATH = os.path.join("outputs", "best.ckpt")

PAST_LEN = 10
FUTURE_LEN = 1
PRED_FRAMES = 20000

OUT_DIR = "outputs"
NPZ_PATH = os.path.join(OUT_DIR, "rollout_pred_gt.npz")
PRED_CSV = os.path.join(OUT_DIR, "ar_predictions.csv")
GT_CSV = os.path.join(OUT_DIR, "ar_groundtruth.csv")
IDX_CSV = os.path.join(OUT_DIR, "ar_frame_indices.csv")


@torch.no_grad()
def rollout(model, gt, seq_len=10, pred_frames=20000, horizon=1):
    """Chunked autoregressive rollout.

    The encoder runs once per chunk of `horizon` frames; the window is then
    advanced by those predicted frames and the encoder runs again. For
    `var_sde` the latent is redrawn at each step inside a chunk while the
    mixture stays frozen, so `horizon` sets how often the posterior is
    refreshed, decoupling the evaluation horizon from the training one.
    """
    device = next(model.parameters()).device
    model.future_len = int(horizon)
    T, N, D = gt.shape
    assert D == 2

    gt_full = gt.copy()
    pred_full = np.zeros((pred_frames, N, 2), dtype=np.float32)

    ctx = torch.from_numpy(gt[:seq_len]).float().unsqueeze(0).to(device)
    ctx = model.apply_pbc(ctx)

    t = 0
    while t < pred_frames:
        y_pred, _ = model(ctx, y_gt=None, teacher_forcing_prob=0.0)

        k = min(horizon, pred_frames - t)
        y_pred = y_pred[:, :k]

        pred_full[t:t + k] = y_pred.squeeze(0).cpu().numpy()

        ctx = torch.cat([ctx[:, k:], y_pred], dim=1)
        t += k

    return pred_full, gt_full


def load_model(ckpt_path: str, model_type: str, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)

    if looks_legacy(state_dict):
        # Build a fresh model via the v1 factory (defaults match legacy).
        # train.py overrides at training time get persisted in the legacy ckpt
        # under `hyper_parameters`; pass them through if present.
        legacy_hp = ckpt.get("hyper_parameters", {}) or {}
        # Filter to keys that build_model accepts; unknown keys are dropped.
        passthrough = {
            k: v for k, v in legacy_hp.items() if k in {
                "future_len", "learning_rate", "box_min", "box_max",
                "thermal_noise", "lambda_drift", "distance", "grid_size",
                "sigma_px", "kernel_size", "jitter", "huber_beta", "delta_clip",
                "teacher_forcing_start", "teacher_forcing_end", "teacher_forcing_epochs",
                "beta", "lambda_pos", "lambda_delta", "lambda_repulse",
                "lambda_vel", "lambda_motion",
                "frame_feat_dim", "enc_hidden_dim", "latent_dim", "dec_hidden_dim",
                "num_proteins", "point_dim",
            }
        }
        model = build_model(model_type, **passthrough)
        remapped = remap_legacy_state_dict(state_dict)
        missing, unexpected = model.load_state_dict(remapped, strict=False)
        if missing or unexpected:
            print(f"[eval] legacy load missing={list(missing)} unexpected={list(unexpected)}")
        return model

    # Native TrajectoryModel checkpoint.
    from var_model.trajectory_model import TrajectoryModel
    return TrajectoryModel.load_from_checkpoint(ckpt_path, map_location=device)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-type", default="var")
    p.add_argument("--ckpt", default=CKPT_PATH)
    p.add_argument("--data-path", default=CSV_PATH)
    p.add_argument("--past-len", type=int, default=PAST_LEN)
    p.add_argument("--future-len", type=int, default=FUTURE_LEN)
    p.add_argument("--pred-frames", type=int, default=PRED_FRAMES)
    p.add_argument("--normalize", default="z_norm", choices=("none", "z_norm"),
                   help="Must match the scheme the checkpoint was trained with.")
    return p.parse_args()


def main():
    args = parse_args()
    norm_mode = None if args.normalize == "none" else args.normalize

    # The rollout has to happen in the space the model was trained in: its box
    # and delta clip are stored in those units. Outputs are converted back to
    # Angstrom before saving so every model is scored on the same scale.
    ds = ProteinTrajectoryDataset(
        args.data_path,
        sequence_length=args.past_len,
        lookahead=args.future_len,
        stride=1,
        normalize=norm_mode,
    )
    gt = np.asarray(ds.data, dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(args.ckpt, args.model_type, device)
    model.eval().to(device)

    pred, gt = rollout(
        model,
        gt=gt,
        seq_len=args.past_len,
        pred_frames=args.pred_frames,
        horizon=args.future_len,
    )

    if norm_mode == "z_norm":
        pm, ps = ds.pos_mean_raw, ds.pos_std_raw
        pred = pred * ps + pm
        gt = gt * ps + pm
        print(f"[eval] un-normalized to raw units (mean={pm.tolist()}, std={ps.tolist()})")

    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(NPZ_PATH, pred=pred, gt=gt)

    T_pred, N, D = pred.shape
    T_gt = gt.shape[0]
    assert N == 7 and D == 2

    cols = [f"p{i}_{c}" for i in range(7) for c in ("x", "y")]
    pd.DataFrame(pred.reshape(T_pred, 14), columns=cols).to_csv(PRED_CSV, index=False)
    pd.DataFrame(gt.reshape(T_gt, 14), columns=cols).to_csv(GT_CSV, index=False)
    pd.DataFrame({"frame": np.arange(T_pred)}).to_csv(IDX_CSV, index=False)

    print("[eval] saved CSVs with 14 columns per row:")
    print(" ", "ar_predictions.csv")
    print(" ", "ar_groundtruth.csv")


if __name__ == "__main__":
    main()
