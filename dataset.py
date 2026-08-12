# dataset.py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ProteinTrajectoryDataset(Dataset):
    """
    Space-separated file, no header:
      - 85 columns per row
      - col 0 = timestamp
      - remaining 84 cols = 7 proteins * 12 features each
      - XY are FIRST TWO features in each 12-feature block

    So (0-indexed):
      p1 xy = (1,2)
      p2 xy = (13,14)
      ...
      p7 xy = (73,74)

    Returns:
      x: (sequence_length, 7, 2)
      y: (lookahead,       7, 2)
    """
    def __init__(
        self,
        path: str,
        sequence_length: int = 10,
        lookahead: int = 1,
        stride: int = 1,
        num_proteins: int = 7,
        block_stride: int = 12,
        xy_offset_in_block: int = 0,
        normalize: str | None = None,    # None or "z_norm"
    ):
        super().__init__()
        self.sequence_length = int(sequence_length)
        self.lookahead = int(lookahead)
        self.stride = int(stride)
        self.num_proteins = int(num_proteins)

        df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
        df = df.iloc[4762 - 1 : 11103].reset_index(drop=True) # keep frames 4762–11103 = 6342 frames

        expected_cols = 1 + self.num_proteins * block_stride
        if df.shape[1] < expected_cols:
            raise ValueError(f"[dataset] Expected >= {expected_cols} cols, got {df.shape[1]}")

        self.xy_pairs = []
        for k in range(self.num_proteins):
            base = 1 + k * block_stride
            xcol = base + xy_offset_in_block
            ycol = base + xy_offset_in_block + 1
            self.xy_pairs.append((xcol, ycol))

        cols = [] 
        for xc, yc in self.xy_pairs:
            cols += [xc, yc]

        arr = df.iloc[:, cols].to_numpy(dtype=np.float32)     # (T, 14)
        T = arr.shape[0] # number of frames (should be 11103 - 4762 + 1 = 6342)
        self.data = arr.reshape(T, self.num_proteins, 2)      # (T,7,2)

        flat = self.data.reshape(-1, 2)
        # Stats are computed on the raw data BEFORE normalization, so they
        # remain meaningful even after `self.data` is rewritten in z-norm space.
        self.pos_mean_raw = flat.mean(axis=0).astype(np.float32)        # (2,)
        self.pos_std_raw  = flat.std(axis=0).astype(np.float32)
        delta_raw = self.data[1:] - self.data[:-1]
        self.delta_std_raw = delta_raw.reshape(-1, 2).std(axis=0).astype(np.float32)

        self.normalize_mode = normalize
        if normalize == "z_norm":
            self.data = (self.data - self.pos_mean_raw) / self.pos_std_raw
            print(f"[dataset] z-normalized: mean={self.pos_mean_raw.tolist()}, "
                  f"std={self.pos_std_raw.tolist()}")
        elif normalize is not None:
            raise ValueError(f"Unknown normalize mode: {normalize!r}")

        # Recompute min/max in (possibly normalized) data space.
        flat = self.data.reshape(-1, 2)
        self.xy_min = torch.tensor(flat.min(axis=0), dtype=torch.float32)
        self.xy_max = torch.tensor(flat.max(axis=0), dtype=torch.float32)

        total_windows = (T - self.sequence_length - self.lookahead) // self.stride + 1
        if total_windows <= 0:
            raise ValueError(f"[dataset] Not enough frames: T={T}, seq={self.sequence_length}, lookahead={self.lookahead}")
        self.windows = total_windows

        print(f"[dataset] Loaded {T} frames | cols={df.shape[1]}")
        print(f"[dataset] XY pairs (0-index cols): {self.xy_pairs}")
        print(f"[dataset] windows={self.windows} seq={self.sequence_length} lookahead={self.lookahead} stride={self.stride}")
        print(f"[dataset] XY min={self.xy_min.tolist()} max={self.xy_max.tolist()}")

    def __len__(self):
        return self.windows

    def __getitem__(self, idx):
        i = idx * self.stride
        x = self.data[i:i + self.sequence_length]
        y = self.data[i + self.sequence_length:i + self.sequence_length + self.lookahead]
        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


