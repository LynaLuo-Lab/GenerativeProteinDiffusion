"""Score a rollout against the transport metrics reported in the paper.

Reads an NPZ of positions and reports, per array, the anomalous exponent,
the Van Hove variance and the non-Gaussian parameter at each requested lag,
which are the columns of Table 1. Model-agnostic on purpose: the VAR family,
Graphormer and Score Dynamics all write `(T, N, 2)` position arrays, and
comparing them is only meaningful if one procedure scores all of them.

    python analyze.py --npz outputs/rollout_pred_gt.npz
    python analyze.py --npz baselines/graphormer3d/outputs/seed0/rollout.npz --keys pred

Coordinates are unwrapped before scoring; pass `--box 0` if the input is
already unwrapped.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from var_model.metrics import summarize

# Simulation box edge in the coordinate units used by the CSV (Angstrom).
BOX = 3440.0
LAGS = (100, 500, 1000, 2000)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--keys", nargs="*", default=None,
                   help="arrays to score (default: every (T, N, 2) array present)")
    p.add_argument("--box", type=float, default=BOX,
                   help="box edge for unwrapping; 0 to skip unwrapping")
    p.add_argument("--lags", type=int, nargs="*", default=list(LAGS))
    p.add_argument("--out", type=Path, default=None,
                   help="write the full summary as JSON")
    return p.parse_args()


def _as_tracks(arr):
    """Coerce a stored array to (T, N, 2), or return None if it is not one."""
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[-1] == 2:
        return a.astype(np.float64)
    if a.ndim == 2 and a.shape[-1] % 2 == 0:
        return a.reshape(a.shape[0], -1, 2).astype(np.float64)
    return None


def main():
    args = parse_args()
    data = np.load(args.npz)
    keys = args.keys if args.keys else list(data.files)

    report, rows = {}, []
    for key in keys:
        if key not in data:
            print(f"[analyze] no array {key!r} in {args.npz}")
            continue
        pos = _as_tracks(data[key])
        if pos is None:
            continue

        s = summarize(pos, box=(args.box or None), lags=args.lags)
        report[key] = {
            "n_frames": s["n_frames"],
            "n_particles": s["n_particles"],
            "alpha": s["alpha"],
            "sigma2": {str(k): v for k, v in s["sigma2"].items()},
            "ngp": {str(k): v for k, v in s["ngp"].items()},
        }
        rows.append((key, s))

    if not rows:
        raise SystemExit(f"[analyze] no (T, N, 2) arrays found in {args.npz}")

    lags = rows[0][1]["lags"]
    head = f"{'array':<10}{'frames':>8}{'alpha':>18}   " \
           + "".join(f"{'s2@'+str(l):>12}" for l in lags) \
           + "".join(f"{'NGP@'+str(l):>11}" for l in lags)
    print(head)
    print("-" * len(head))
    for key, s in rows:
        a = s["alpha"]
        line = f"{key:<10}{s['n_frames']:>8}{a['alpha']:>10.3f} +/-{a['alpha_sem']:<6.3f}"
        line += "".join(f"{s['sigma2'][l]:>12.2f}" for l in lags)
        line += "".join(f"{s['ngp'][l]:>+11.3f}" for l in lags)
        print(line)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"\n[analyze] wrote {args.out}")


if __name__ == "__main__":
    main()
