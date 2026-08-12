"""Graphormer-3D, ported out of fairseq into a plain torch module + Lightning wrapper.

Adapted from `Graphormer-main/graphormer/models/graphormer_3d.py`. Differences from upstream:
  - No fairseq registration / no `args` namespace; args are constructor kwargs.
  - Energy head + tag encoder removed (we don't have OC20 surface tags or energies).
  - Single atom species (the 7 piezo proteins are physically identical).
  - LightningModule trains with the upstream `mae_deltapos` loss restricted to the per-node
    L1 on z-scored Δposition (the energy term is dropped along with the head).
  - No padding (constant N=7), so no `real_mask` / `padding_mask` plumbing.

What's preserved from upstream:
  - GaussianLayer pairwise distance bias added to attention logits per head.
  - The "blocks × layers" weight-shared encoder loop (line 392 of graphormer_3d.py).
  - NodeTaskHead: standard QK attention probs combined with normalized delta_pos to
    produce a rotation-equivariant per-node 3-vector. This is what makes the model
    actually predict a Δx field rather than a scalar.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------- Building blocks ---------------------------------------------


@torch.jit.script
def softmax_dropout(input: Tensor, dropout_prob: float, is_training: bool) -> Tensor:
    return F.dropout(F.softmax(input, -1), dropout_prob, is_training)


class SelfMultiheadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5
        self.in_proj = nn.Linear(embed_dim, embed_dim * 3, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(self, query: Tensor, attn_bias: Tensor) -> Tensor:
        n_node, n_graph, _ = query.size()
        q, k, v = self.in_proj(query).chunk(3, dim=-1)
        shape = (-1, n_graph * self.num_heads, self.head_dim)
        q = q.contiguous().view(shape).transpose(0, 1) * self.scaling
        k = k.contiguous().view(shape).transpose(0, 1)
        v = v.contiguous().view(shape).transpose(0, 1)

        attn_weights = torch.bmm(q, k.transpose(1, 2)) + attn_bias
        attn_probs = softmax_dropout(attn_weights, self.dropout, self.training)
        attn = torch.bmm(attn_probs, v)
        attn = attn.transpose(0, 1).contiguous().view(n_node, n_graph, self.embed_dim)
        return self.out_proj(attn)


class Graphormer3DEncoderLayer(nn.Module):
    def __init__(self, embed_dim: int, ffn_dim: int, num_heads: int, dropout: float, attn_dropout: float, act_dropout: float) -> None:
        super().__init__()
        self.self_attn = SelfMultiheadAttention(embed_dim, num_heads, attn_dropout)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)
        self.dropout = dropout
        self.act_dropout = act_dropout

    def forward(self, x: Tensor, attn_bias: Tensor) -> Tensor:
        residual = x
        x = self.self_attn_layer_norm(x)
        x = self.self_attn(query=x, attn_bias=attn_bias)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = residual + x

        residual = x
        x = self.final_layer_norm(x)
        x = F.gelu(self.fc1(x))
        x = F.dropout(x, p=self.act_dropout, training=self.training)
        x = self.fc2(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return residual + x


@torch.jit.script
def gaussian(x: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    a = (2 * math.pi) ** 0.5
    return torch.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)


class GaussianLayer(nn.Module):
    """Distance -> learnable Gaussian-RBF feature, with per-edge-type scale/shift."""

    def __init__(self, K: int = 64, edge_types: int = 1) -> None:
        super().__init__()
        self.K = K
        self.means = nn.Embedding(1, K)
        self.stds = nn.Embedding(1, K)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)
        nn.init.uniform_(self.means.weight, 0, 3)
        nn.init.uniform_(self.stds.weight, 0, 3)
        nn.init.constant_(self.mul.weight, 1)
        nn.init.constant_(self.bias.weight, 0)

    def forward(self, x: Tensor, edge_types: Tensor) -> Tensor:
        mul = self.mul(edge_types)
        bias = self.bias(edge_types)
        x = mul * x.unsqueeze(-1) + bias
        x = x.expand(-1, -1, -1, self.K)
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        return gaussian(x.float(), mean, std).type_as(self.means.weight)


class NonLinear(nn.Module):
    def __init__(self, d_in: int, d_out: int, d_hidden: Optional[int] = None) -> None:
        super().__init__()
        d_hidden = d_hidden if d_hidden is not None else d_in
        self.layer1 = nn.Linear(d_in, d_hidden)
        self.layer2 = nn.Linear(d_hidden, d_out)

    def forward(self, x: Tensor) -> Tensor:
        return self.layer2(F.gelu(self.layer1(x)))


class NodeTaskHead(nn.Module):
    """Per-node 3-vector readout. Rotation-equivariant by construction:
    multiplies the (scalar) attention probabilities by normalized delta_pos and projects."""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.scaling = (embed_dim // num_heads) ** -0.5
        self.force_proj1 = nn.Linear(embed_dim, 1)
        self.force_proj2 = nn.Linear(embed_dim, 1)
        self.force_proj3 = nn.Linear(embed_dim, 1)

    def forward(self, query: Tensor, attn_bias: Tensor, delta_pos: Tensor) -> Tensor:
        bsz, n_node, _ = query.size()
        q = self.q_proj(query).view(bsz, n_node, self.num_heads, -1).transpose(1, 2) * self.scaling
        k = self.k_proj(query).view(bsz, n_node, self.num_heads, -1).transpose(1, 2)
        v = self.v_proj(query).view(bsz, n_node, self.num_heads, -1).transpose(1, 2)
        attn = q @ k.transpose(-1, -2)
        attn_probs = softmax_dropout(attn.view(-1, n_node, n_node) + attn_bias, 0.1, self.training).view(
            bsz, self.num_heads, n_node, n_node
        )
        rot_attn_probs = attn_probs.unsqueeze(-1) * delta_pos.unsqueeze(1).type_as(attn_probs)  # (B, H, N, N, 3)
        rot_attn_probs = rot_attn_probs.permute(0, 1, 4, 2, 3)  # (B, H, 3, N, N)
        x = rot_attn_probs @ v.unsqueeze(2)  # (B, H, 3, N, d)
        x = x.permute(0, 3, 2, 1, 4).contiguous().view(bsz, n_node, 3, -1)
        f1 = self.force_proj1(x[:, :, 0, :]).view(bsz, n_node, 1)
        f2 = self.force_proj2(x[:, :, 1, :]).view(bsz, n_node, 1)
        f3 = self.force_proj3(x[:, :, 2, :]).view(bsz, n_node, 1)
        return torch.cat([f1, f2, f3], dim=-1).float()


# ---------------------------- Graphormer3D model ------------------------------------------


class Graphormer3D(nn.Module):
    """Plain-torch port of fairseq's Graphormer3D (energy head removed).

    Inputs:
        atoms: (B, N) long, all 1 (single species).
        pos:   (B, N, 3) float.

    Output:
        delta_pos: (B, N, 3) — predicted per-node displacement (z-scored if loss z-scores).
    """

    def __init__(
        self,
        num_atom_types: int = 2,  # 0 = padding, 1 = real
        num_layers: int = 4,
        num_blocks: int = 1,
        embed_dim: int = 128,
        ffn_dim: int = 256,
        num_heads: int = 8,
        num_kernel: int = 64,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        act_dropout: float = 0.0,
        input_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_atom_types = num_atom_types
        self.num_blocks = num_blocks
        self.embed_dim = embed_dim
        self.input_dropout = input_dropout

        edge_types = num_atom_types * num_atom_types
        self.atom_encoder = nn.Embedding(num_atom_types, embed_dim, padding_idx=0)
        self.gbf = GaussianLayer(num_kernel, edge_types)
        self.bias_proj = NonLinear(num_kernel, num_heads)
        self.edge_proj = nn.Linear(num_kernel, embed_dim)

        self.layers = nn.ModuleList(
            [
                Graphormer3DEncoderLayer(embed_dim, ffn_dim, num_heads, dropout, attn_dropout, act_dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(embed_dim)
        self.node_proc = NodeTaskHead(embed_dim, num_heads)

    def forward(self, atoms: Tensor, pos: Tensor) -> Tensor:
        B, N = atoms.size()
        delta_pos = pos.unsqueeze(1) - pos.unsqueeze(2)  # (B, N, N, 3)
        dist = delta_pos.norm(dim=-1)  # (B, N, N)
        delta_pos = delta_pos / (dist.unsqueeze(-1) + 1e-5)  # unit directions

        edge_type = atoms.view(B, N, 1) * self.num_atom_types + atoms.view(B, 1, N)
        gbf_feature = self.gbf(dist, edge_type)  # (B, N, N, K)

        node_feat = self.atom_encoder(atoms) + self.edge_proj(gbf_feature.sum(dim=-2))  # (B, N, D)
        x = F.dropout(node_feat, p=self.input_dropout, training=self.training)
        x = x.transpose(0, 1).contiguous()  # (N, B, D)

        attn_bias = self.bias_proj(gbf_feature).permute(0, 3, 1, 2).contiguous()  # (B, H, N, N)
        attn_bias_flat = attn_bias.view(-1, N, N)

        for _ in range(self.num_blocks):
            for layer in self.layers:
                x = layer(x, attn_bias_flat)

        x = self.final_ln(x).transpose(0, 1)  # (B, N, D)
        return self.node_proc(x, attn_bias_flat, delta_pos)


# ---------------------------- LightningModule ---------------------------------------------


class PiezoFlatDataset(torch.utils.data.Dataset):
    """One sample = (pos[t], pos[t+interval]); model trains to predict their difference.

    No PyG; just dense tensors of shape (N, 3) per sample. Stacks naturally to (B, N, 3).
    """

    def __init__(self, pos: np.ndarray, interval: int = 1) -> None:
        super().__init__()
        assert pos.ndim == 3 and pos.shape[-1] == 3
        self.pos = pos.astype(np.float32)
        self.interval = int(interval)
        self.length = len(self.pos) - self.interval
        if self.length <= 0:
            raise ValueError(f"interval={interval} too large for trajectory length {len(self.pos)}")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        x = torch.from_numpy(self.pos[idx])  # (N, 3)
        dx = torch.from_numpy(self.pos[idx + self.interval] - self.pos[idx])  # (N, 3)
        return x, dx


class PiezoFlatDataModule(L.LightningDataModule):
    def __init__(
        self,
        npz_path: str,
        interval: int = 1,
        batch_size: int = 128,
        num_workers: int = 4,
        val_fraction: float = 0.1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.npz_path = npz_path
        self.interval = interval
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_fraction = val_fraction

    def setup(self, stage: Optional[str] = None) -> None:
        data = np.load(self.npz_path)
        pos = data["pos"]
        T = len(pos)
        n_val = max(1, int(round(T * self.val_fraction)))
        n_train = T - n_val
        self.train_set = PiezoFlatDataset(pos[:n_train], interval=self.interval)
        self.val_set = PiezoFlatDataset(pos[n_train:], interval=self.interval)

    def _loader(self, ds: PiezoFlatDataset, shuffle: bool) -> torch.utils.data.DataLoader:
        return torch.utils.data.DataLoader(
            ds,
            shuffle=shuffle,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=False,
        )

    def train_dataloader(self):
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_set, shuffle=False)


class LitGraphormer3D(L.LightningModule):
    """Native Graphormer3D training: L1 loss on z-scored Δposition (mae_deltapos minus the
    energy term). The z-scoring constants are computed empirically from the training NPZ
    rather than copied from OC20."""

    def __init__(
        self,
        num_layers: int = 4,
        num_blocks: int = 1,
        embed_dim: int = 128,
        ffn_dim: int = 256,
        num_heads: int = 8,
        num_kernel: int = 64,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        act_dropout: float = 0.0,
        input_dropout: float = 0.0,
        learn_rate: float = 1e-4,
        d_mean: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        d_std: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.model = Graphormer3D(
            num_atom_types=2,
            num_layers=num_layers,
            num_blocks=num_blocks,
            embed_dim=embed_dim,
            ffn_dim=ffn_dim,
            num_heads=num_heads,
            num_kernel=num_kernel,
            dropout=dropout,
            attn_dropout=attn_dropout,
            act_dropout=act_dropout,
            input_dropout=input_dropout,
        )
        self.learn_rate = learn_rate
        self.register_buffer("d_mean", torch.tensor(d_mean, dtype=torch.float))
        self.register_buffer("d_std", torch.tensor(d_std, dtype=torch.float))

    def _step(self, batch: Tuple[Tensor, Tensor]) -> Tensor:
        pos, dx_true = batch  # (B, N, 3) each
        B, N, _ = pos.shape
        atoms = torch.ones(B, N, dtype=torch.long, device=pos.device)  # all "real, species 1"
        dx_pred = self.model(atoms, pos)
        dx_target = (dx_true - self.d_mean) / self.d_std
        return F.l1_loss(dx_pred, dx_target)

    def training_step(self, batch, batch_idx):
        loss = self._step(batch)
        self.log("train_loss", loss, on_epoch=True, on_step=False, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._step(batch)
        self.log("val_loss", loss, on_epoch=True, on_step=False, prog_bar=True)

    @torch.no_grad()
    def predict_dx(self, pos: Tensor) -> Tensor:
        """Convenience for rollout: returns un-scaled Δx in original coordinate units."""
        if pos.dim() == 2:
            pos = pos.unsqueeze(0)
        B, N, _ = pos.shape
        atoms = torch.ones(B, N, dtype=torch.long, device=pos.device)
        dx_z = self.model(atoms, pos)
        return dx_z * self.d_std + self.d_mean

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.learn_rate)
