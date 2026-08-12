"""Diagnostic Lightning callbacks: weight & gradient norms per module,
and per-loss × per-module gradient attribution.

Use these to figure out which parts of the network actually receive
training signal and which losses are responsible for that signal.
Lossy schemes (e.g. the encoder being dead, the latent collapsing) are
much easier to spot from grad norms than from final-loss numbers alone.
"""
from __future__ import annotations

import csv
import os
from typing import Iterable, Sequence

import torch
from pytorch_lightning.callbacks import Callback


def _module_l2(module: torch.nn.Module, attr: str) -> float:
    """L2 norm over all `param.<attr>` (e.g. 'data' or 'grad') tensors."""
    total = 0.0
    for p in module.parameters():
        t = getattr(p, attr, None)
        if t is None:
            continue
        total += float(t.detach().pow(2).sum().item())
    return total ** 0.5


class GradWeightTracker(Callback):
    """Per-epoch weight & grad L2 norms for top-level submodules of the model.

    Logs `grad/{module}_l2` and `weight/{module}_l2` to whatever logger
    is attached. Also writes a CSV at `<csv_dir>/grad_weight.csv`.
    """
    def __init__(
        self,
        modules: Sequence[str] = ("encoder", "latent_head", "decoder"),
        csv_dir: str | None = None,
    ):
        super().__init__()
        self.modules = tuple(modules)
        self.csv_dir = csv_dir
        self._epoch_grad_sumsq: dict[str, float] = {m: 0.0 for m in self.modules}
        self._epoch_steps: int = 0

    # ---- accumulate per-step squared grad norms, average per epoch ----
    def on_after_backward(self, trainer, pl_module):
        for name in self.modules:
            mod = getattr(pl_module, name, None)
            if mod is None:
                continue
            sq = 0.0
            for p in mod.parameters():
                if p.grad is not None:
                    sq += float(p.grad.detach().pow(2).sum().item())
            self._epoch_grad_sumsq[name] += sq
        self._epoch_steps += 1

    def on_train_epoch_end(self, trainer, pl_module):
        if self._epoch_steps == 0:
            return
        row = {"epoch": int(trainer.current_epoch)}
        for name in self.modules:
            mean_sq = self._epoch_grad_sumsq[name] / self._epoch_steps
            grad_l2 = mean_sq ** 0.5
            mod = getattr(pl_module, name, None)
            weight_l2 = _module_l2(mod, "data") if mod is not None else 0.0
            pl_module.log(f"grad/{name}_l2", grad_l2,
                          on_epoch=True, on_step=False)
            pl_module.log(f"weight/{name}_l2", weight_l2,
                          on_epoch=True, on_step=False)
            row[f"grad_{name}"] = grad_l2
            row[f"weight_{name}"] = weight_l2
        # reset
        self._epoch_grad_sumsq = {m: 0.0 for m in self.modules}
        self._epoch_steps = 0

        if self.csv_dir:
            os.makedirs(self.csv_dir, exist_ok=True)
            path = os.path.join(self.csv_dir, "grad_weight.csv")
            new_file = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if new_file:
                    w.writeheader()
                w.writerow(row)


class PerLossGradAttribution(Callback):
    """Every `every_n_epochs`, decompose the gradient by loss term.

    For each loss component (pos_mse, lmotion, ldrift, kl) the
    callback runs one diagnostic batch through the model, calls .backward()
    on `weight * loss_term` alone, and records the L2 grad norm that lands
    in each top-level submodule. This shows *which loss is training what*.

    Cost: ~6 extra forward+backward passes every N epochs on one batch.
    """
    def __init__(
        self,
        every_n_epochs: int = 5,
        modules: Sequence[str] = ("encoder", "latent_head", "decoder"),
        csv_dir: str | None = None,
    ):
        super().__init__()
        self.every_n_epochs = int(every_n_epochs)
        self.modules = tuple(modules)
        self.csv_dir = csv_dir
        self._cached_batch = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Cache one fresh batch each epoch for the diagnostic
        self._cached_batch = (batch[0].detach().clone(), batch[1].detach().clone())

    def _backward_term(self, pl_module, x, y, term: str, weight: float) -> dict[str, float]:
        pl_module.zero_grad(set_to_none=True)
        tfp = pl_module._teacher_forcing_prob()
        y_pred, aux = pl_module(x, y_gt=y, teacher_forcing_prob=tfp)
        ls = pl_module.compute_losses(x, y, y_pred, aux)
        scaled = weight * ls[term]
        if not isinstance(scaled, torch.Tensor) or not scaled.requires_grad:
            return {m: 0.0 for m in self.modules}
        scaled.backward()
        norms = {}
        for m in self.modules:
            mod = getattr(pl_module, m, None)
            norms[m] = _module_l2(mod, "grad") if mod is not None else 0.0
        pl_module.zero_grad(set_to_none=True)
        return norms

    def on_train_epoch_end(self, trainer, pl_module):
        e = int(trainer.current_epoch)
        if (e % self.every_n_epochs) != 0:
            return
        if self._cached_batch is None:
            return

        x, y = self._cached_batch
        x = x.to(pl_module.device); y = y.to(pl_module.device)

        terms = [
            ("pos_mse",  float(pl_module.lambda_pos)),
            ("lmotion",  float(pl_module.lambda_delta)),
            ("ldrift",   float(pl_module.lambda_drift)),
            ("lgauss",   float(getattr(pl_module, "lambda_gauss", 0.0))),
            ("kl",       float(pl_module.beta)),
        ]

        was_training = pl_module.training
        pl_module.train()  # measure under training-mode dropout / sampling

        row = {"epoch": e}
        for term, weight in terms:
            norms = self._backward_term(pl_module, x, y, term, weight)
            for m in self.modules:
                key = f"gattr/{term}_{m}"
                pl_module.log(key, norms[m], on_epoch=True, on_step=False)
                row[f"{term}_{m}"] = norms[m]
            row[f"{term}_weight"] = weight

        if not was_training:
            pl_module.eval()

        if self.csv_dir:
            os.makedirs(self.csv_dir, exist_ok=True)
            path = os.path.join(self.csv_dir, "grad_attribution.csv")
            new_file = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if new_file:
                    w.writeheader()
                w.writerow(row)
