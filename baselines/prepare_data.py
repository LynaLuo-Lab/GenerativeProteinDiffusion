"""CSV -> NPZ shared by both baselines (score-dynamics, graphormer3d).

Mirrors dataset.py: keeps frames 4762..11103 (1-indexed inclusive, 6342 frames),
extracts the centroid xy of each of the 7 proteins, pads z=0 to give (T, 7, 3).

Also computes the empirical std of one-step displacements so train scripts can pick `scale`
that puts displacements near unit variance (matches the diffusion forward process and
the z-scoring used by Graphormer3D's mae_deltapos loss).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NUM_PROTEINS = 7
BLOCK_STRIDE = 12
XY_OFFSET = 0  # centroid is the first 3 features of each 12-feature block; we take xy only

DEFAULT_CSV = Path(__file__).resolve().parents[1] / "data" / "unwrapped_output1.csv"
DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "piezo_centroids_xy.npz"


def load_centroid_xy(csv_path: Path) -> np.ndarray:
    df = pd.read_csv(csv_path, sep=r"\s+", header=None, engine="python")
    df = df.iloc[4762 - 1 : 11103].reset_index(drop=True)  # match dataset.py
    cols: list[int] = []
    for k in range(NUM_PROTEINS):
        base = 1 + k * BLOCK_STRIDE
        cols += [base + XY_OFFSET, base + XY_OFFSET + 1]
    arr = df.iloc[:, cols].to_numpy(dtype=np.float32)  # (T, 14)
    T = arr.shape[0]
    return arr.reshape(T, NUM_PROTEINS, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    xy = load_centroid_xy(args.csv)  # (T, 7, 2)
    T = xy.shape[0]

    pos = np.concatenate([xy, np.zeros((T, NUM_PROTEINS, 1), dtype=np.float32)], axis=-1)  # (T, 7, 3)

    disp = pos[1:] - pos[:-1]
    disp_std = float(disp.std())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, pos=pos, disp_std=np.float32(disp_std))
    print(f"[prepare_data] wrote {args.out}  pos={pos.shape}  disp_std={disp_std:.4f}")
    print(f"[prepare_data] suggested scale = 1/disp_std = {1.0 / disp_std:.6f}")


if __name__ == "__main__":
    main()
