"""Vendored score-dynamics Lightning module + dataset.

Adapted from graphite-main/notebooks/score-dynamics/lit/{modules,datamodules}.
Differences from upstream:
  - reads NPZ (no h5py dep)
  - fully connected graph built by hand (no torch-cluster dep; radius_graph
    requires that extension which is a pain to install)
  - no random SO(3) augmentation (we are 2D xy padded to z=0; uniform 3D rotation
    would mix the dummy z dim into x,y and corrupt the signal)
  - pin_memory=False (project policy: pin_memory + persistent_workers + reload_dataloaders breaks)
  - temporal 90/10 train/val split, not random, since adjacent frames are highly correlated

Architecture is unchanged: ScoreDynamicsEncoder(species,bonds,disp,t) ->
MeshGraphNets Processor -> MGN Decoder -> per-atom 3-vector noise prediction.
Loss is the upstream MSE on predicted noise (DPM-Solver VP forward process).
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import List, Tuple

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from graphite.diffusion import DPMSolverDiffuser
from graphite.nn import MLP
from graphite.nn.basis import GaussianRandomFourierFeatures
from graphite.nn.models.mgn import Decoder, Processor


# ---------------------------- Network -----------------------------------------------------

class ScoreDynamicsEncoder(nn.Module):
    """Verbatim port from notebooks/score-dynamics/lit/modules/noise_net.py."""

    def __init__(self, init_atm_dim: int, init_bnd_dim: int, dim: int = 128) -> None:
        super().__init__()
        self.embed_atm = nn.Sequential(MLP([init_atm_dim, dim, dim], act=nn.SiLU()), nn.LayerNorm(dim))
        self.embed_bnd = nn.Sequential(MLP([init_bnd_dim, dim, dim], act=nn.SiLU()), nn.LayerNorm(dim))
        self.embed_time = nn.Sequential(
            GaussianRandomFourierFeatures(dim, input_dim=1),
            MLP([dim, dim, dim], act=nn.SiLU()),
            nn.LayerNorm(dim),
        )

    def forward(self, x_atm: Tensor, x_bnd: Tensor, dx: Tensor, t: Tensor, bnd_index: Tensor) -> Tuple[Tensor, Tensor]:
        h_atm = self.embed_atm(x_atm) + self.embed_time(t)
        i, j = bnd_index[0], bnd_index[1]
        disp_bnd_vec = x_bnd[:, :3] + dx[j] - dx[i]
        disp_bnd_len = torch.linalg.norm(disp_bnd_vec, dim=-1, keepdim=True)
        h_bnd = self.embed_bnd(torch.hstack([x_bnd, disp_bnd_vec, disp_bnd_len]))
        return h_atm, h_bnd


class ScoreDynamicsModel(nn.Module):
    def __init__(self, encoder: nn.Module, processor: nn.Module, decoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.processor = processor
        self.decoder = decoder

    def forward(self, x_atm: Tensor, bnd_index: Tensor, x_bnd: Tensor, x: Tensor, t: Tensor) -> Tensor:
        h_atm, h_bnd = self.encoder(x_atm, x_bnd, x, t, bnd_index)
        h_atm, _ = self.processor(h_atm, bnd_index, h_bnd)
        return self.decoder(h_atm)


# ---------------------------- Dataset / DataModule ----------------------------------------

class PiezoTrajDataset(torch.utils.data.Dataset):
    """One sample = (pos[t], disp = pos[t+interval] - pos[t]) for a single graph."""

    def __init__(self, pos: np.ndarray, interval: int = 1, scale: float = 1.0) -> None:
        super().__init__()
        assert pos.ndim == 3 and pos.shape[-1] == 3, f"expected (T,N,3), got {pos.shape}"
        self.pos = pos.astype(np.float32)
        self.interval = int(interval)
        self.scale = float(scale)
        self.length = len(self.pos) - self.interval
        if self.length <= 0:
            raise ValueError(f"interval={interval} larger than trajectory length {len(self.pos)}")
        N = self.pos.shape[1]
        # Single species: one-hot of width 1 = constant 1.0 per node
        self._z = torch.ones(N, 1, dtype=torch.float)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Data:
        pos = self.pos[idx] * self.scale
        disp = (self.pos[idx + self.interval] - self.pos[idx]) * self.scale
        return Data(
            pos=torch.from_numpy(pos),
            disp=torch.from_numpy(disp),
            z=self._z.clone(),
        )


class PiezoTrajDataModule(L.LightningDataModule):
    def __init__(
        self,
        npz_path: str,
        interval: int = 1,
        scale: float = 1.0,
        batch_size: int = 128,
        num_workers: int = 4,
        val_fraction: float = 0.1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.npz_path = npz_path
        self.interval = interval
        self.scale = scale
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_fraction = val_fraction

    def setup(self, stage: str | None = None) -> None:
        data = np.load(self.npz_path)
        pos = data["pos"]  # (T, N, 3)
        T = len(pos)
        n_val = max(1, int(round(T * self.val_fraction)))
        n_train = T - n_val
        self.train_set = PiezoTrajDataset(pos[:n_train], interval=self.interval, scale=self.scale)
        self.val_set = PiezoTrajDataset(pos[n_train:], interval=self.interval, scale=self.scale)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_set,
            shuffle=True,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=False,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_set,
            shuffle=False,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=False,
        )


# ---------------------------- LightningModule ---------------------------------------------

class LitScoreDynamics(L.LightningModule):
    """Native score-dynamics training: predict noise on the displacement field."""

    def __init__(
        self,
        num_species: int = 1,
        num_convs: int = 4,
        dim: int = 128,
        out_dim: int = 3,
        cutoff: float = 1e9,  # fully connected for N=7
        ema_decay: float = 0.9999,
        learn_rate: float = 1e-4,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.model = ScoreDynamicsModel(
            encoder=ScoreDynamicsEncoder(num_species, init_bnd_dim=4 * 2, dim=dim),
            processor=Processor(num_convs=num_convs, node_dim=dim, edge_dim=dim),
            decoder=Decoder(node_dim=dim, out_dim=out_dim),
        )
        ema_avg = lambda avg, p, n: ema_decay * avg + (1 - ema_decay) * p
        self.ema_model = torch.optim.swa_utils.AveragedModel(self.model, avg_fn=ema_avg)

        self.diffuser = DPMSolverDiffuser(schedule="linear")
        self.cutoff = cutoff
        self.learn_rate = learn_rate

    # --- graph construction -------------------------------------------------

    @staticmethod
    def _fully_connected_batch_edges(B: int, N: int, device) -> Tensor:
        """Per-graph all-pairs (no self-loops), with each graph offset by k*N.

        Returns edge_index of shape (2, B*N*(N-1)).
        Replaces radius_graph for our N=7 case so we don't need torch-cluster.
        """
        i, j = torch.meshgrid(
            torch.arange(N, device=device),
            torch.arange(N, device=device),
            indexing="ij",
        )
        mask = i != j
        intra = torch.stack([i[mask], j[mask]], dim=0)  # (2, N*(N-1))
        offsets = (torch.arange(B, device=device) * N).view(B, 1, 1)
        return (intra.unsqueeze(0) + offsets).transpose(0, 1).reshape(2, -1)

    def molecular_graph(self, batch: Data) -> Data:
        B = batch.num_graphs
        N = batch.pos.shape[0] // B
        batch.edge_index = self._fully_connected_batch_edges(B, N, batch.pos.device)
        i, j = batch.edge_index
        bond_vec = batch.pos[j] - batch.pos[i]
        bond_len = bond_vec.norm(dim=-1, keepdim=True)
        batch.edge_attr = torch.hstack([bond_vec, bond_len])
        return batch

    # --- training/eval steps ------------------------------------------------

    def _get_loss(self, batch: Data) -> Tensor:
        lambdas = torch.empty(batch.num_graphs, 1, device=batch.pos.device).uniform_(
            self.diffuser.lambda_max, self.diffuser.lambda_min
        )
        t = self.diffuser.t_lambda(lambdas)[batch.batch]
        disp, eps = self.diffuser.forward_noise(batch.disp, t)
        pred_eps = self.model(batch.z, batch.edge_index, batch.edge_attr, disp, t)
        return F.mse_loss(pred_eps, eps)

    def training_step(self, batch: Data, batch_idx: int) -> Tensor:
        batch = self.molecular_graph(batch)
        loss = self._get_loss(batch)
        self.log("train_loss", loss, on_epoch=True, on_step=False, prog_bar=True, batch_size=batch.num_graphs)
        return loss

    def validation_step(self, batch: Data, batch_idx: int) -> None:
        batch = self.molecular_graph(batch)
        loss = self._get_loss(batch)
        self.log("val_loss", loss, on_epoch=True, on_step=False, prog_bar=True, batch_size=batch.num_graphs)

    def configure_optimizers(self):
        return torch.optim.RAdam(self.model.parameters(), lr=self.learn_rate)

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        self.ema_model.update_parameters(self.model)
