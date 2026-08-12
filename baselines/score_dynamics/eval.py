"""Autoregressive rollout from a trained score-dynamics checkpoint.

Mirrors eval.py output (rollout_pred_gt.npz, ar_predictions.csv,
ar_groundtruth.csv, ar_frame_indices.csv with columns p{i}_{x,y}) so the
two models can be compared by the same downstream metric.

Score-dynamics is Markovian — only the most recent frame matters at rollout time —
so PAST_LEN is just a starting offset into the GT, not a context window.
"""
from __future__ import annotations

import argparse
import functools
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from score_dynamics_module import LitScoreDynamics

HERE = Path(__file__).resolve().parent
DEFAULT_NPZ = HERE.parent / "data" / "piezo_centroids_xy.npz"
DEFAULT_CKPT = HERE / "outputs" / "best.ckpt"
DEFAULT_OUT = HERE / "outputs"

NUM_PROTEINS = 7
PAST_LEN = 10
PRED_FRAMES = 20000
DPM_STEPS = 20

# Same PBC box as the VAR model
BOX_MIN = np.array([-1720.0, -1720.0], dtype=np.float32)
BOX_MAX = np.array([+1720.0, +1720.0], dtype=np.float32)
BOX_SIZE = BOX_MAX - BOX_MIN


def wrap_pbc_xy(xy: np.ndarray) -> np.ndarray:
    """xy: (..., 2). Wraps to [BOX_MIN, BOX_MAX) per the VAR pipeline's convention."""
    return ((xy - BOX_MIN) % BOX_SIZE) + BOX_MIN


def fully_connected_edges(N: int, device) -> torch.Tensor:
    """Return (2, N*(N-1)) edge_index of a directed fully-connected graph (no self-loops)."""
    i, j = torch.meshgrid(torch.arange(N, device=device), torch.arange(N, device=device), indexing="ij")
    mask = i != j
    return torch.stack([i[mask], j[mask]], dim=0)


@torch.no_grad()
def rollout(
    lit: LitScoreDynamics,
    init_pos_3d: np.ndarray,  # (N, 3) starting position, scaled units
    scale: float,
    pred_frames: int,
    dpm_steps: int,
    use_ema: bool = True,
) -> np.ndarray:
    """Returns (pred_frames, N, 2) unwrapped predictions in *original* (un-scaled) xy units."""
    device = next(lit.parameters()).device
    N = init_pos_3d.shape[0]
    edge_index = fully_connected_edges(N, device)
    z = torch.ones(N, 1, dtype=torch.float, device=device)

    model = lit.ema_model if use_ema else lit.model
    model.eval()

    pos = torch.from_numpy(init_pos_3d).to(device)  # in scaled units
    pred_unwrapped = np.zeros((pred_frames, N, 2), dtype=np.float32)

    for t in range(pred_frames):
        # Build edge attributes from the *current* (scaled) geometry
        i, j = edge_index[0], edge_index[1]
        bond_vec = pos[j] - pos[i]
        bond_len = bond_vec.norm(dim=-1, keepdim=True)
        edge_attr = torch.hstack([bond_vec, bond_len])

        # Reverse diffusion to sample a (scaled) displacement
        x_T = torch.randn_like(pos)
        noise_fn = functools.partial(model, x_atm=z, bnd_index=edge_index, x_bnd=edge_attr)
        xs = lit.diffuser.reverse_denoise(x_T, noise_fn, lit.diffuser.solver3, M=dpm_steps)
        dx = xs[-1]

        pos = pos + dx
        # Save un-scaled xy. Leave z drifting; we won't use it.
        pred_unwrapped[t] = (pos[:, :2] / scale).cpu().numpy()

    return pred_unwrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--past-len", type=int, default=PAST_LEN, help="GT frame index to start rollout from (mirrors the VAR pipeline)")
    ap.add_argument("--pred-frames", type=int, default=PRED_FRAMES)
    ap.add_argument("--dpm-steps", type=int, default=DPM_STEPS)
    ap.add_argument("--no-ema", action="store_true", help="use the live model rather than the EMA copy")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    lit = LitScoreDynamics.load_from_checkpoint(str(args.ckpt), map_location=device)
    lit = lit.to(device).eval()

    npz = np.load(args.npz)
    pos_full = npz["pos"]  # (T, N, 3) un-scaled
    scale = 1.0 / float(npz["disp_std"])  # must match what train.py used

    # Initial state: same starting frame the VAR pipeline uses (last of the 10-frame context).
    start_idx = args.past_len - 1
    init_pos_3d = (pos_full[start_idx] * scale).astype(np.float32)

    pred_unwrapped = rollout(
        lit=lit,
        init_pos_3d=init_pos_3d,
        scale=scale,
        pred_frames=args.pred_frames,
        dpm_steps=args.dpm_steps,
        use_ema=not args.no_ema,
    )

    pred = wrap_pbc_xy(pred_unwrapped)  # match the VAR pipeline's apply_pbc behavior at save time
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
