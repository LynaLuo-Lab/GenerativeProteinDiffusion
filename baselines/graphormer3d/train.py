"""Train the Graphormer-3D baseline on the PIEZO trajectory.

Uses the upstream `mae_deltapos` loss restricted to the per-node L1 on z-scored Δposition
(the energy term is dropped along with the energy head). Z-scoring constants are computed
from the training NPZ rather than copied from OC20.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import lightning as L
import numpy as np
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from graphormer3d_module import LitGraphormer3D, PiezoFlatDataModule

HERE = Path(__file__).resolve().parent
DEFAULT_NPZ = HERE.parent / "data" / "piezo_centroids_xy.npz"


def compute_dxyz_stats(npz_path: Path, interval: int) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Empirical per-axis mean/std of one-step Δposition. Replaces OC20's hard-coded constants."""
    pos = np.load(npz_path)["pos"]
    dxyz = pos[interval:] - pos[:-interval]  # (T-interval, N, 3)
    flat = dxyz.reshape(-1, 3)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    # Guard against zero std on the dummy z axis (we padded z=0)
    std = np.where(std < 1e-6, 1.0, std)
    return tuple(mean.tolist()), tuple(std.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    ap.add_argument("--interval", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-epochs", type=int, default=500)
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--num-blocks", type=int, default=1)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--ffn-dim", type=int, default=256)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--num-kernel", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--log-name", default="graphormer3d")
    ap.add_argument("--accelerator", default="auto")
    ap.add_argument("--devices", default="auto")
    ap.add_argument("--precision", default="32-true")
    args = ap.parse_args()

    L.seed_everything(args.seed, workers=True)

    d_mean, d_std = compute_dxyz_stats(args.npz, args.interval)
    print(f"[train] Δpos z-score: mean={d_mean}  std={d_std}")

    dm = PiezoFlatDataModule(
        npz_path=str(args.npz),
        interval=args.interval,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    model = LitGraphormer3D(
        num_layers=args.num_layers,
        num_blocks=args.num_blocks,
        embed_dim=args.embed_dim,
        ffn_dim=args.ffn_dim,
        num_heads=args.num_heads,
        num_kernel=args.num_kernel,
        learn_rate=args.lr,
        d_mean=d_mean,
        d_std=d_std,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.out_dir / "lit_logs"
    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        logger=TensorBoardLogger(save_dir=str(log_dir), name=args.log_name),
        callbacks=[
            ModelCheckpoint(
                dirpath=str(args.out_dir),
                filename="best",
                monitor="val_loss",
                mode="min",
                save_top_k=1,
                save_last=True,
            ),
        ],
    )
    trainer.fit(model, dm)


if __name__ == "__main__":
    main()
