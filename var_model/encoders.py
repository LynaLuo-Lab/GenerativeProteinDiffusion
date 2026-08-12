"""Encoder components.

Contract:
    forward(x_past, box_min, box_max) -> hidden: (B, enc_hidden_dim)

The orchestrator passes box buffers explicitly so encoders are pure modules
(no shared state with the Lightning module beyond what's passed in).

Encoders may apply training-only data augmentation (e.g. thermal noise)
internally — that mirrors the legacy v1 behavior.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from var_model.pbc import apply_pbc, pbc_diff
from var_model.voxelizer import Voxelizer2DScatter


class FrameEncoder2D(nn.Module):
    """Rasterize points -> small CNN -> per-frame feature."""
    def __init__(self, frame_feat_dim=64, grid_size=128, sigma_px=1.5, kernel_size=7, jitter=0.0):
        super().__init__()
        self.vox = Voxelizer2DScatter(
            grid_size=grid_size, sigma_px=sigma_px,
            kernel_size=kernel_size, jitter=jitter,
        )
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        d = grid_size // 8
        self.proj = nn.Sequential(
            nn.Linear(64 * d * d, 128), nn.ReLU(inplace=True),
            nn.Linear(128, frame_feat_dim), nn.ReLU(inplace=True),
        )

    def forward(self, pts_b72, box_min, box_max):
        vox = self.vox(pts_b72, box_min, box_max)
        feat = self.cnn(vox)
        return self.proj(torch.flatten(feat, 1))


class CNNLSTMEncoder(nn.Module):
    """Per-frame CNN -> LSTM over time -> last hidden state.

    Mirrors v1 ProteinTrajectoryVAE.encode() up to (but not including) the
    mu/logvar projection — that lives in the latent head.

    Submodule construction order (frame_encoder -> lstm) is preserved so
    legacy v1 weights initialize from the same RNG state under the same seed.
    """
    out_dim_attr = "enc_hidden_dim"

    def __init__(
        self,
        num_proteins=7,
        point_dim=2,
        frame_feat_dim=64,
        enc_hidden_dim=64,
        grid_size=128,
        sigma_px=1.5,
        kernel_size=7,
        jitter=0.0,
        thermal_noise=0.1,
        dropout=0.1,
    ):
        super().__init__()
        self.N = int(num_proteins)
        self.D = int(point_dim)
        self.enc_hidden_dim = int(enc_hidden_dim)
        self.thermal_noise = float(thermal_noise)

        self.frame_encoder = FrameEncoder2D(
            frame_feat_dim=frame_feat_dim,
            grid_size=grid_size,
            sigma_px=sigma_px,
            kernel_size=kernel_size,
            jitter=jitter,
        )
        self.lstm_enc = nn.LSTM(frame_feat_dim, enc_hidden_dim, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_past, box_min, box_max):
        B, T, _, _ = x_past.shape
        x_past = apply_pbc(x_past, box_min, box_max)
        x_flat = x_past.reshape(B * T, self.N, self.D)

        if self.training and self.thermal_noise > 0:
            x_flat = x_flat + torch.randn_like(x_flat) * self.thermal_noise
            x_flat = apply_pbc(x_flat, box_min, box_max)

        f = self.frame_encoder(x_flat, box_min, box_max)
        f = self.dropout(f).reshape(B, T, -1)
        _, (h, _) = self.lstm_enc(f)
        return h[-1]


class DenseGATLayer(nn.Module):
    """Multi-head graph attention over a complete graph, with edge features.

    The protein set is small and always fully connected, so attention is a
    dense (N, N) tensor and no neighbour-list extension is needed — the same
    reason the Graphormer port here builds its graph by hand.

    Edge features enter twice, as in the usual attention-with-edges
    formulation: once in the attention logit and once in the message.
    """
    def __init__(self, in_dim, out_dim, heads=4, edge_dim=3,
                 negative_slope=0.2, dropout=0.0):
        super().__init__()
        if out_dim % heads:
            raise ValueError(f"out_dim {out_dim} must be divisible by heads {heads}")
        self.H = int(heads)
        self.dh = out_dim // self.H
        self.negative_slope = float(negative_slope)

        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, 1, self.H, self.dh))
        self.att_dst = nn.Parameter(torch.empty(1, 1, self.H, self.dh))
        self.att_edge = nn.Parameter(torch.empty(1, 1, 1, self.H, self.dh))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.dropout = nn.Dropout(dropout)

        for p in (self.att_src, self.att_dst, self.att_edge):
            nn.init.xavier_uniform_(p.view(1, -1))

    def forward(self, h, edge):
        B, N, _ = h.shape
        x = self.lin(h).view(B, N, self.H, self.dh)                    # (B, N, H, dh)
        e = self.lin_edge(edge).view(B, N, N, self.H, self.dh)         # (B, N, N, H, dh)

        a_src = (x * self.att_src).sum(-1)                             # (B, N, H)
        a_dst = (x * self.att_dst).sum(-1)                             # (B, N, H)
        a_e = (e * self.att_edge).sum(-1)                              # (B, N, N, H)

        logits = F.leaky_relu(
            a_src.unsqueeze(2) + a_dst.unsqueeze(1) + a_e, self.negative_slope,
        )
        alpha = self.dropout(torch.softmax(logits, dim=2))             # over neighbours j

        msg = x.unsqueeze(1) + e                                       # (B, N, N, H, dh)
        out = (alpha.unsqueeze(-1) * msg).sum(dim=2)                   # (B, N, H, dh)
        return out.reshape(B, N, self.H * self.dh) + self.bias


class GATLSTMEncoder(nn.Module):
    """Per-frame graph attention over the proteins -> LSTM over time.

    Drop-in replacement for `CNNLSTMEncoder`: same contract, same recurrence,
    only the per-frame spatial embedding changes. Instead of rasterizing the
    centroids onto a grid and convolving, each frame is treated as a complete
    graph on the N proteins and encoded by attention over it.

    Working in xy only, the geometry is fed in a translation-invariant form:
    node inputs are box-normalized positions and every edge carries the
    minimum-image displacement and separation, so the encoder sees the same
    configuration the same way wherever it sits in the periodic box. Pooling
    over nodes is a mean, which keeps the permutation invariance that
    rasterization gave the CNN.
    """
    out_dim_attr = "enc_hidden_dim"

    def __init__(
        self,
        num_proteins=7,
        point_dim=2,
        frame_feat_dim=64,
        enc_hidden_dim=64,
        gat_hidden=64,
        gat_heads=4,
        gat_layers=2,
        thermal_noise=0.1,
        dropout=0.1,
    ):
        super().__init__()
        self.N = int(num_proteins)
        self.D = int(point_dim)
        self.enc_hidden_dim = int(enc_hidden_dim)
        self.thermal_noise = float(thermal_noise)

        edge_dim = self.D + 1                      # min-image displacement + distance
        self.node_in = nn.Linear(self.D, gat_hidden)
        self.gat = nn.ModuleList([
            DenseGATLayer(gat_hidden, gat_hidden, heads=gat_heads,
                          edge_dim=edge_dim, dropout=dropout)
            for _ in range(int(gat_layers))
        ])
        self.proj = nn.Sequential(
            nn.Linear(gat_hidden, 128), nn.ReLU(inplace=True),
            nn.Linear(128, frame_feat_dim), nn.ReLU(inplace=True),
        )
        self.lstm_enc = nn.LSTM(frame_feat_dim, enc_hidden_dim, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def _frame_features(self, pts, box_min, box_max):
        """pts: (M, N, D) wrapped positions -> (M, frame_feat_dim)."""
        box = (box_max - box_min).to(pts.device)

        # Node inputs: position normalized to [-1, 1] across the box.
        h = self.node_in(2.0 * (pts - box_min) / box - 1.0)

        d = pbc_diff(pts.unsqueeze(2), pts.unsqueeze(1), box_min, box_max)   # (M, N, N, D)
        r = d.pow(2).sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        edge = torch.cat([d / box, r / box.norm()], dim=-1)

        for layer in self.gat:
            h = h + F.relu(layer(h, edge))
        return self.proj(h.mean(dim=1))

    def forward(self, x_past, box_min, box_max):
        B, T, _, _ = x_past.shape
        x_past = apply_pbc(x_past, box_min, box_max)
        x_flat = x_past.reshape(B * T, self.N, self.D)

        if self.training and self.thermal_noise > 0:
            x_flat = x_flat + torch.randn_like(x_flat) * self.thermal_noise
            x_flat = apply_pbc(x_flat, box_min, box_max)

        f = self._frame_features(x_flat, box_min, box_max)
        f = self.dropout(f).reshape(B, T, -1)
        _, (h, _) = self.lstm_enc(f)
        return h[-1]


class MultiRateCNNLSTMEncoder(nn.Module):
    """Per-frame CNN -> one LSTM per temporal sampling rate -> concatenated states.

    The single LSTM in `CNNLSTMEncoder` reads the window at one resolution,
    so short-time fluctuation and window-scale trend compete for the same
    hidden state. Here each rate gets its own LSTM: rate 1 reads every frame,
    rate 5 every fifth, rate 10 every tenth. The final hidden states are
    concatenated, so the latent head sees `len(rates) * enc_hidden_dim` while
    the window length and latent width are both unchanged.

    Subsampling is anchored at the end of the window, so the most recent frame
    is included at every rate — it is the frame the decoder is seeded from.
    The CNN is shared across rates; only the recurrence is duplicated.
    """
    out_dim_attr = "out_dim"

    def __init__(
        self,
        num_proteins=7,
        point_dim=2,
        frame_feat_dim=64,
        enc_hidden_dim=64,
        grid_size=128,
        sigma_px=1.5,
        kernel_size=7,
        jitter=0.0,
        thermal_noise=0.1,
        dropout=0.1,
        rates=(1, 5, 10),
    ):
        super().__init__()
        self.N = int(num_proteins)
        self.D = int(point_dim)
        self.enc_hidden_dim = int(enc_hidden_dim)
        self.thermal_noise = float(thermal_noise)

        self.rates = tuple(int(r) for r in rates)
        if not self.rates or any(r < 1 for r in self.rates):
            raise ValueError(f"rates must be positive integers, got {rates!r}")
        self.out_dim = self.enc_hidden_dim * len(self.rates)

        self.frame_encoder = FrameEncoder2D(
            frame_feat_dim=frame_feat_dim,
            grid_size=grid_size,
            sigma_px=sigma_px,
            kernel_size=kernel_size,
            jitter=jitter,
        )
        self.lstm_enc = nn.ModuleList([
            nn.LSTM(frame_feat_dim, enc_hidden_dim, num_layers=1, batch_first=True)
            for _ in self.rates
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_past, box_min, box_max):
        B, T, _, _ = x_past.shape
        x_past = apply_pbc(x_past, box_min, box_max)
        x_flat = x_past.reshape(B * T, self.N, self.D)

        if self.training and self.thermal_noise > 0:
            x_flat = x_flat + torch.randn_like(x_flat) * self.thermal_noise
            x_flat = apply_pbc(x_flat, box_min, box_max)

        f = self.frame_encoder(x_flat, box_min, box_max)
        f = self.dropout(f).reshape(B, T, -1)

        states = []
        for rate, lstm in zip(self.rates, self.lstm_enc):
            _, (h, _) = lstm(f[:, (T - 1) % rate::rate])
            states.append(h[-1])
        return torch.cat(states, dim=-1)
