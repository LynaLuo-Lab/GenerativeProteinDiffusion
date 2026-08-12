"""Decoder components.

Contract:
    forward(z, last_ctx, box_min, box_max,
            future_len, y_gt=None, teacher_forcing_prob=0.0) -> y_pred
        z:        (B, latent_dim)
        last_ctx: (B, 1, N, D)
        y_pred:   (B, future_len, N, D), wrapped to PBC

The orchestrator passes future_len in at call time so it can be ramped
or scheduled at the trainer level if desired (today it's a fixed config).
"""
import torch
import torch.nn as nn

from var_model.pbc import apply_pbc


_ACT = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh, "silu": nn.SiLU}


class GRUARDecoder(nn.Module):
    """Autoregressive GRU decoder with delta-clipping and PBC wrapping.

    `condition_input` selects what the GRU is fed at each step:
      - "last_ctx" (v1 default): feed the previous (or teacher-forced)
        absolute wrapped position. Bit-perfect with the legacy decode_ar.
      - "latent":   feed Linear(latent_dim -> N*D)(z), broadcast across
        all decoder steps. Cuts the position bypass so the decoder must
        route trajectory information through the latent.
      - "zeros":    feed zeros. Decoder runs purely from its hidden-state
        evolution; latent only enters via the h0 = tanh(z_to_h(z)) init.

    For modes other than "last_ctx", the residual integration is still
    `next_xy = pbc(last_xy + delta)`, so positional information is kept
    in the rollout chain — just not fed into the GRU as input.

    Construction order for "last_ctx": z_to_h, gru_dec, out_delta (v1
    parity). The optional `z_to_input` projection is appended last and
    is only constructed when needed, so v1 weight init is unaffected.
    """
    def __init__(
        self,
        latent_dim=32,
        dec_hidden_dim=64,
        num_proteins=7,
        point_dim=2,
        delta_clip=10.0,
        condition_input: str = "last_ctx",
        output_scale: float = 1.0,
    ):
        super().__init__()
        self.N = int(num_proteins)
        self.D = int(point_dim)
        self.delta_clip = float(delta_clip)
        self.output_scale = float(output_scale)
        self.condition_input = str(condition_input)
        if self.condition_input not in {"last_ctx", "latent", "zeros"}:
            raise ValueError(f"Unknown condition_input: {self.condition_input!r}")

        # v1 construction order preserved.
        self.z_to_h = nn.Linear(latent_dim, dec_hidden_dim)
        self.gru_dec = nn.GRU(
            input_size=self.N * self.D,
            hidden_size=dec_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.out_delta = nn.Linear(dec_hidden_dim, self.N * self.D)
        # Only constructed for "latent" mode so v1 init RNG is untouched.
        self.z_to_input = (
            nn.Linear(latent_dim, self.N * self.D)
            if self.condition_input == "latent" else None
        )

    # ---------- legacy "last_ctx" path (verbatim, kept bit-perfect with v1) ----------
    def _forward_last_ctx(self, z, last_ctx, box_min, box_max,
                          future_len, y_gt, teacher_forcing_prob):
        B = z.size(0)
        h = torch.tanh(self.z_to_h(z)).unsqueeze(0)
        inp = apply_pbc(last_ctx, box_min, box_max).reshape(B, 1, -1)

        outs = []
        for t in range(future_len):
            out, h = self.gru_dec(inp, h)
            delta = self.out_delta(out) / self.output_scale
            delta = torch.clamp(delta, -self.delta_clip, self.delta_clip)

            next_flat = inp + delta
            next_xy = apply_pbc(next_flat.view(B, 1, self.N, self.D), box_min, box_max)
            next_flat = next_xy.view(B, 1, -1)

            outs.append(next_xy)

            use_gt = (
                self.training and y_gt is not None
                and teacher_forcing_prob > 0.0
                and torch.rand(1, device=inp.device).item() < teacher_forcing_prob
            )
            if use_gt:
                inp = apply_pbc(y_gt[:, t:t + 1], box_min, box_max).reshape(B, 1, -1)
            else:
                inp = next_flat

        return torch.cat(outs, dim=1)

    # ---------- new path: GRU input from latent (or zeros), positions only via residual ----------
    def _forward_decoupled(self, z, last_ctx, box_min, box_max,
                           future_len, y_gt, teacher_forcing_prob):
        B = z.size(0)
        h = torch.tanh(self.z_to_h(z)).unsqueeze(0)

        if self.condition_input == "latent":
            gru_input = self.z_to_input(z).unsqueeze(1)                          # (B, 1, N*D)
        else:  # zeros
            gru_input = z.new_zeros(B, 1, self.N * self.D)

        last_xy = apply_pbc(last_ctx, box_min, box_max)                          # (B, 1, N, D)

        outs = []
        for t in range(future_len):
            out, h = self.gru_dec(gru_input, h)
            delta = torch.clamp(self.out_delta(out) / self.output_scale,
                                -self.delta_clip, self.delta_clip)
            next_xy = apply_pbc(
                last_xy.view(B, 1, self.N, self.D) + delta.view(B, 1, self.N, self.D),
                box_min, box_max,
            )
            outs.append(next_xy)

            use_gt = (
                self.training and y_gt is not None
                and teacher_forcing_prob > 0.0
                and torch.rand(1, device=gru_input.device).item() < teacher_forcing_prob
            )
            last_xy = (
                apply_pbc(y_gt[:, t:t + 1], box_min, box_max) if use_gt else next_xy
            )
            # gru_input stays fixed (latent-only or zeros) across the AR loop.

        return torch.cat(outs, dim=1)

    def forward(
        self,
        z,
        last_ctx,
        box_min,
        box_max,
        future_len,
        y_gt=None,
        teacher_forcing_prob=0.0,
    ):
        if self.condition_input == "last_ctx":
            return self._forward_last_ctx(
                z, last_ctx, box_min, box_max, future_len, y_gt, teacher_forcing_prob,
            )
        return self._forward_decoupled(
            z, last_ctx, box_min, box_max, future_len, y_gt, teacher_forcing_prob,
        )


class GRUStochasticDecoder(nn.Module):
    """Autoregressive GRU whose per-step output is a distribution, not a point.

    `GRUARDecoder` reads a displacement straight off the hidden state, so once
    `z` is drawn the rest of the rollout is deterministic and all of the
    model's stochasticity sits in the encoder. Here the output layer emits a
    mean and a log-variance per protein per step, and the displacement is
    drawn with the reparameterization trick, spreading displacement
    uncertainty over the whole horizon instead of concentrating it in `z`.

    Clipping is applied after sampling: the sampled displacement is the one
    that integrates, so it is the one that has to stay physical. `logvar` is
    clamped to keep `exp(0.5 * logvar)` finite early in training, before the
    reconstruction terms have pulled the scale down.

    Construction order (z_to_h, gru_dec, out_delta) matches `GRUARDecoder`;
    only `out_delta` is twice as wide.
    """
    def __init__(
        self,
        latent_dim=32,
        dec_hidden_dim=64,
        num_proteins=7,
        point_dim=2,
        delta_clip=10.0,
        output_scale: float = 1.0,
        logvar_min: float = -10.0,
        logvar_max: float = 4.0,
    ):
        super().__init__()
        self.N = int(num_proteins)
        self.D = int(point_dim)
        self.delta_clip = float(delta_clip)
        self.output_scale = float(output_scale)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)

        self.z_to_h = nn.Linear(latent_dim, dec_hidden_dim)
        self.gru_dec = nn.GRU(
            input_size=self.N * self.D,
            hidden_size=dec_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.out_delta = nn.Linear(dec_hidden_dim, 2 * self.N * self.D)

    def forward(
        self,
        z,
        last_ctx,
        box_min,
        box_max,
        future_len,
        y_gt=None,
        teacher_forcing_prob=0.0,
    ):
        B = z.size(0)
        h = torch.tanh(self.z_to_h(z)).unsqueeze(0)
        inp = apply_pbc(last_ctx, box_min, box_max).reshape(B, 1, -1)

        outs = []
        for t in range(future_len):
            out, h = self.gru_dec(inp, h)
            mu, logvar = self.out_delta(out).chunk(2, dim=-1)
            logvar = torch.clamp(logvar, self.logvar_min, self.logvar_max)
            delta = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
            delta = torch.clamp(delta / self.output_scale,
                                -self.delta_clip, self.delta_clip)

            next_xy = apply_pbc((inp + delta).view(B, 1, self.N, self.D),
                                box_min, box_max)
            outs.append(next_xy)

            use_gt = (
                self.training and y_gt is not None
                and teacher_forcing_prob > 0.0
                and torch.rand(1, device=inp.device).item() < teacher_forcing_prob
            )
            inp = (
                apply_pbc(y_gt[:, t:t + 1], box_min, box_max).reshape(B, 1, -1)
                if use_gt else next_xy.view(B, 1, -1)
            )

        return torch.cat(outs, dim=1)


class MLPDecoder(nn.Module):
    """MLP decoder: z -> Δ. Position only enters via residual integration.

    `delta = MLP(z)`; `next_xy = pbc(last_xy + clamp(delta, ±delta_clip))`.
    No recurrence, no GRU hidden state — much less expressivity than
    GRUARDecoder, which is the point: it forces the encoder/latent stack
    to actually carry trajectory information.

    Param count vs. GRUARDecoder("latent" mode):
      * GRU stack (z_to_h + GRU + out_delta + z_to_input) ≈ 18,800 params
      * MLP (latent_dim -> hidden -> N*D, default 32 -> 64 -> 14) ≈ 3,000 params

    For future_len > 1 the same `delta = MLP(z)` is applied at every
    integration step, since the input is constant. Pass a `z_sampler` to
    forward() to draw a fresh `z` per step instead: the mixture parameters
    stay frozen for the whole rollout and only the noise varies between
    steps, which is what makes the rollout an SDE integration rather than a
    constant-velocity extrapolation.
    """
    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 64,
        num_proteins: int = 7,
        point_dim: int = 2,
        delta_clip: float = 10.0,
        num_layers: int = 2,
        activation: str = "relu",
        output_scale: float = 1.0,
    ):
        super().__init__()
        self.N = int(num_proteins)
        self.D = int(point_dim)
        self.delta_clip = float(delta_clip)
        self.output_scale = float(output_scale)
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if activation not in _ACT:
            raise ValueError(f"Unknown activation: {activation!r}. "
                             f"Choose from {list(_ACT)}.")

        layers: list[nn.Module] = []
        in_dim = int(latent_dim)
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(_ACT[activation]())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, self.N * self.D))
        self.net = nn.Sequential(*layers)

    def _delta(self, z):
        B = z.size(0)
        return torch.clamp(self.net(z) / self.output_scale,
                           -self.delta_clip, self.delta_clip) \
            .view(B, 1, self.N, self.D)

    def forward(
        self,
        z,
        last_ctx,
        box_min,
        box_max,
        future_len,
        y_gt=None,
        teacher_forcing_prob=0.0,
        z_sampler=None,
    ):
        delta = self._delta(z)
        last_xy = apply_pbc(last_ctx, box_min, box_max)

        outs = []
        for t in range(future_len):
            if z_sampler is not None and t > 0:
                delta = self._delta(z_sampler())
            next_xy = apply_pbc(last_xy + delta, box_min, box_max)
            outs.append(next_xy)

            use_gt = (
                self.training and y_gt is not None
                and teacher_forcing_prob > 0.0
                and torch.rand(1, device=z.device).item() < teacher_forcing_prob
            )
            last_xy = (
                apply_pbc(y_gt[:, t:t + 1], box_min, box_max) if use_gt else next_xy
            )

        return torch.cat(outs, dim=1)
