"""Train the score-dynamics baseline on the PIEZO trajectory.

Usage:
    python ../prepare_data.py    # writes ../data/piezo_centroids_xy.npz (run once)
    python train.py              # trains for `--max-epochs` epochs

The default `--scale` of 0 means "auto" — the script reads disp_std from the NPZ
and sets scale = 1/disp_std so one-step displacements have unit variance, which
is the regime the VP forward process expects.

When swept across seeds via SLURM array, pass `--seed N --out-dir outputs/seedN`
so checkpoints from different seeds don't collide.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import lightning as L
import numpy as np
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from score_dynamics_module import LitScoreDynamics, PiezoTrajDataModule

HERE = Path(__file__).resolve().parent
DEFAULT_NPZ = HERE.parent / "data" / "piezo_centroids_xy.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    ap.add_argument("--interval", type=int, default=1, help="frame stride between input pos and target disp")
    ap.add_argument("--scale", type=float, default=0.0, help="0 = auto from disp_std")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-epochs", type=int, default=500)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--num-convs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs", help="where best.ckpt is written")
    ap.add_argument("--log-name", default="score_dynamics", help="TensorBoard run name")
    ap.add_argument("--accelerator", default="auto")
    ap.add_argument("--devices", default="auto")
    ap.add_argument("--precision", default="32-true")
    args = ap.parse_args()

    L.seed_everything(args.seed, workers=True)

    if args.scale <= 0.0:
        disp_std = float(np.load(args.npz)["disp_std"])
        args.scale = 1.0 / disp_std
        print(f"[train] auto scale = 1/disp_std = {args.scale:.6f}")

    dm = PiezoTrajDataModule(
        npz_path=str(args.npz),
        interval=args.interval,
        scale=args.scale,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    model = LitScoreDynamics(
        num_species=1,
        num_convs=args.num_convs,
        dim=args.dim,
        out_dim=3,
        cutoff=1e9,
        learn_rate=args.lr,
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
