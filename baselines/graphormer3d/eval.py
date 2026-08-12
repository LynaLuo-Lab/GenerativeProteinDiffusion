"""Autoregressive rollout from a trained Graphormer3D checkpoint.

Mirrors eval.py output format (rollout_pred_gt.npz, ar_predictions.csv,
ar_groundtruth.csv, ar_frame_indices.csv with columns p{i}_{x,y}).

Graphormer3D is deterministic: one forward pass per step, no diffusion sampling.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from graphormer3d_module import LitGraphormer3D

HERE = Path(__file__).resolve().parent
DEFAULT_NPZ = HERE.parent / "data" / "piezo_centroids_xy.npz"
DEFAULT_CKPT = HERE / "outputs" / "best.ckpt"
DEFAULT_OUT = HERE / "outputs"

NUM_PROTEINS = 7
PAST_LEN = 10
PRED_FRAMES = 20000

BOX_MIN = np.array([-1720.0, -1720.0], dtype=np.float32)
BOX_MAX = np.array([+1720.0, +1720.0], dtype=np.float32)
BOX_SIZE = BOX_MAX - BOX_MIN


def wrap_pbc_xy(xy: np.ndarray) -> np.ndarray:
    return ((xy - BOX_MIN) % BOX_SIZE) + BOX_MIN


@torch.no_grad()
def rollout(lit: LitGraphormer3D, init_pos_3d: np.ndarray, pred_frames: int) -> np.ndarray:
    """Returns (pred_frames, N, 2) unwrapped predictions."""
    device = next(lit.parameters()).device
    lit.eval()
    pos = torch.from_numpy(init_pos_3d).to(device)  # (N, 3) un-scaled
    N = pos.shape[0]
    pred_unwrapped = np.zeros((pred_frames, N, 2), dtype=np.float32)

    for t in range(pred_frames):
        dx = lit.predict_dx(pos)[0]  # (N, 3) un-scaled
        pos = pos + dx
        pred_unwrapped[t] = pos[:, :2].cpu().numpy()
    return pred_unwrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--past-len", type=int, default=PAST_LEN)
    ap.add_argument("--pred-frames", type=int, default=PRED_FRAMES)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    lit = LitGraphormer3D.load_from_checkpoint(str(args.ckpt), map_location=device)
    lit = lit.to(device).eval()

    pos_full = np.load(args.npz)["pos"]  # (T, N, 3) un-scaled
    start_idx = args.past_len - 1
    init_pos_3d = pos_full[start_idx].astype(np.float32)

    pred_unwrapped = rollout(lit, init_pos_3d, args.pred_frames)

    pred = wrap_pbc_xy(pred_unwrapped)
    gt = pos_full[..., :2].astype(np.float32)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_dir / "rollout_pred_gt.npz", pred=pred, gt=gt)

    cols = [f"p{i}_{c}" for i in range(NUM_PROTEINS) for c in ("x", "y")]
    pd.DataFrame(pred.reshape(pred.shape[0], NUM_PROTEINS * 2), columns=cols).to_csv(
        args.out_dir / "ar_predictions.csv", index=False
    )
    pd.DataFrame(gt.reshape(gt.shape[0], NUM_PROTEINS * 2), columns=cols).to_csv(
        args.out_dir / "ar_groundtruth.csv", index=False
    )
    pd.DataFrame({"frame": np.arange(pred.shape[0])}).to_csv(
        args.out_dir / "ar_frame_indices.csv", index=False
    )

    print(f"[eval] wrote {args.out_dir}/rollout_pred_gt.npz  pred={pred.shape}  gt={gt.shape}")


if __name__ == "__main__":
    main()
