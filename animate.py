import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

PRED = os.path.join("outputs", "rollout_pred_gt.npz")
OUT_MP4 = os.path.join("outputs", "animation_xy.mp4")

BOX_MIN = (-3400.0, -3400.0)
BOX_MAX = ( 3400.0,  3400.0)

FPS = 30


def main():
    if not os.path.exists(PRED):
        raise FileNotFoundError(f"Missing {PRED}. Run eval.py first.")

    data = np.load(PRED)
    pred = data["pred"]   # (T_pred, N, 2)
    gt   = data["gt"]     # (T_gt, N, 2)

    T_pred, N, _ = pred.shape
    T_gt = gt.shape[0]

    # ---- Pad GT with NaNs so it disappears after it ends ----
    if T_gt < T_pred:
        pad = np.full((T_pred - T_gt, N, 2), np.nan, dtype=gt.dtype)
        gt = np.concatenate([gt, pad], axis=0)

    print("[animate] frames:", T_pred, "proteins:", N)

    colors = plt.cm.tab10(np.linspace(0, 1, N))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(BOX_MIN[0], BOX_MAX[0])
    ax.set_ylim(BOX_MIN[1], BOX_MAX[1])
    ax.set_aspect("equal")
    ax.set_title("Protein Trajectories (GT = X, Pred = circles)")

    # ---- Create scatters with FIXED N points ----
    gt_scatter = ax.scatter(
        gt[0, :, 0],
        gt[0, :, 1],
        c=colors,
        s=60,
        marker="x",
        label="GT"
    )

    pred_scatter = ax.scatter(
        pred[0, :, 0],
        pred[0, :, 1],
        c=colors,
        s=80,
        marker="o",
        label="Pred"
    )

    ax.legend(loc="upper right")

    # ---- Animation update ----
    def update(frame):
        gt_scatter.set_offsets(gt[frame])     # NaNs = invisible
        pred_scatter.set_offsets(pred[frame])
        ax.set_title(f"Frame {frame+1}/{T_pred}")
        return gt_scatter, pred_scatter

    ani = FuncAnimation(
        fig,
        update,
        frames=T_pred,
        interval=1000 // FPS,
        blit=False
    )

    # ---- Save video ----
    os.makedirs(os.path.dirname(OUT_MP4), exist_ok=True)
    print(f"[SAVE] MP4 -> {OUT_MP4}")
    ani.save(OUT_MP4, writer="ffmpeg", fps=FPS)

    plt.close(fig)


if __name__ == "__main__":
    main()
