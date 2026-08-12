"""Concrete model factories.

Each factory bundles a (encoder, latent, decoder) selection plus default
hyperparameters into a configured `TrajectoryModel`. Factories register
themselves under a `model_type` string used by `build_model`.

The five paper models are `var`, `var_mulstm`, `var_dls`, `var_gmm` and
`var_sde`. The `v1_cnn_vae` / `v2_cnn_gmm` / `v3_cnn_gmm_noctx` /
`v4_cnn_gmm_mlp` names are the development names for the same builds and
stay registered so existing checkpoints keep loading.

Add a new model:
    @register_model("my_variant")
    def build_my_variant(**overrides):
        cfg = {**_V1_DEFAULTS, **overrides}
        return _model(cfg, _encoder_cfg(cfg), latent_cfg, decoder_cfg)
"""
import inspect

from var_model.registry import register_model
from var_model.trajectory_model import TrajectoryModel


# Default hyperparameters reproduce v1 ProteinTrajectoryVAE defaults exactly.
_V1_DEFAULTS = dict(
    num_proteins=7,
    point_dim=2,
    future_len=1,
    # v1 frame/encoder/latent/decoder dims
    frame_feat_dim=64,
    enc_hidden_dim=64,
    latent_dim=32,
    dec_hidden_dim=64,
    # raster
    grid_size=128,
    sigma_px=1.5,
    kernel_size=7,
    jitter=0.0,
    # rollout / loss
    huber_beta=5.0,
    delta_clip=10.0,
    distance=300.0,
    # optimization / loss weights (v1 defaults)
    learning_rate=3e-4,
    thermal_noise=0.1,
    beta=0.02,
    lambda_pos=0.3,
    lambda_delta=0.5,
    lambda_repulse=1.0,
    lambda_drift=0.1,
    lambda_vel=0.2,
    lambda_motion=0.2,
    # teacher forcing
    teacher_forcing_start=0.6,
    teacher_forcing_end=0.0,
    teacher_forcing_epochs=60,
    # box
    box_min=(-1720.0, -1720.0),
    box_max=(1720.0, 1720.0),
)

# Keys the TrajectoryModel constructor accepts, minus the three component
# cfgs. Derived from the signature rather than listed by hand: a hand-written
# list silently drops any option added later, which is how `use_lr_scheduler`
# and `target_delta_std` came to be ignored when train.py passed them.
_MODEL_KEYS = frozenset(
    inspect.signature(TrajectoryModel.__init__).parameters
) - {"self", "encoder_cfg", "latent_cfg", "decoder_cfg"}


def _encoder_cfg(cfg, type="cnn_lstm", **extra):
    return dict(
        type=type,
        num_proteins=cfg["num_proteins"],
        point_dim=cfg["point_dim"],
        frame_feat_dim=cfg["frame_feat_dim"],
        enc_hidden_dim=cfg["enc_hidden_dim"],
        grid_size=cfg["grid_size"],
        sigma_px=cfg["sigma_px"],
        kernel_size=cfg["kernel_size"],
        jitter=cfg["jitter"],
        thermal_noise=cfg["thermal_noise"],
        dropout=0.1,
        **extra,
    )


def _gat_encoder_cfg(cfg, **extra):
    """Encoder cfg for the GAT baseline. No raster keys — there is no grid."""
    return dict(
        type="gat_lstm",
        num_proteins=cfg["num_proteins"],
        point_dim=cfg["point_dim"],
        frame_feat_dim=cfg["frame_feat_dim"],
        enc_hidden_dim=cfg["enc_hidden_dim"],
        thermal_noise=cfg["thermal_noise"],
        dropout=0.1,
        **extra,
    )


def _gmm_cfg(cfg, in_dim, num_components, gumbel_tau, eval_hard):
    return dict(
        type="gmm_vae",
        in_dim=in_dim,
        latent_dim=cfg["latent_dim"],
        num_components=int(num_components),
        gumbel_tau=float(gumbel_tau),
        eval_hard=bool(eval_hard),
    )


def _gru_cfg(cfg, **extra):
    return dict(
        type="gru_ar",
        latent_dim=cfg["latent_dim"],
        dec_hidden_dim=cfg["dec_hidden_dim"],
        num_proteins=cfg["num_proteins"],
        point_dim=cfg["point_dim"],
        delta_clip=cfg["delta_clip"],
        **extra,
    )


def _model(cfg, encoder_cfg, latent_cfg, decoder_cfg, **extra):
    passthrough = {k: v for k, v in cfg.items() if k in _MODEL_KEYS}
    passthrough.update(extra)
    return TrajectoryModel(
        encoder_cfg=encoder_cfg,
        latent_cfg=latent_cfg,
        decoder_cfg=decoder_cfg,
        **passthrough,
    )


@register_model("var")
@register_model("v1_cnn_vae")
def build_var(**overrides):
    """VAR. Bit-perfect rebuild of legacy `ProteinTrajectoryVAE`.

    Same submodule construction order, same forward-pass formulas. Under
    a fixed torch seed the resulting parameter tensors and forward outputs
    match the legacy class to numerical precision.
    """
    cfg = {**_V1_DEFAULTS, **overrides}
    latent_cfg = dict(
        type="gaussian_vae",
        in_dim=cfg["enc_hidden_dim"],
        latent_dim=cfg["latent_dim"],
    )
    return _model(cfg, _encoder_cfg(cfg), latent_cfg, _gru_cfg(cfg))


@register_model("var_mulstm")
def build_var_mulstm(rates=(1, 5, 10), **overrides):
    """VAR-MuLSTM. One LSTM per temporal sampling rate, states concatenated.

    Everything downstream of the encoder is unchanged from `var`; the latent
    head just widens to `len(rates) * enc_hidden_dim` to consume the
    concatenated states. Window length and latent width are untouched, so
    the extra capacity buys temporal resolution rather than depth.
    """
    cfg = {**_V1_DEFAULTS, **overrides}
    rates = tuple(int(r) for r in rates)
    latent_cfg = dict(
        type="gaussian_vae",
        in_dim=cfg["enc_hidden_dim"] * len(rates),
        latent_dim=cfg["latent_dim"],
    )
    return _model(
        cfg,
        _encoder_cfg(cfg, type="multirate_cnn_lstm", rates=rates),
        latent_cfg,
        _gru_cfg(cfg),
    )


@register_model("var_dls")
def build_var_dls(logvar_min=-10.0, logvar_max=4.0, **overrides):
    """VAR-DLS. Displacements are sampled at the decoder, not read off it.

    Encoder and latent match `var`; the GRU emits a mean and log-variance
    per protein per step and the displacement is reparameterized from them,
    so noise enters at every step of the horizon rather than once per window.
    """
    cfg = {**_V1_DEFAULTS, **overrides}
    latent_cfg = dict(
        type="gaussian_vae",
        in_dim=cfg["enc_hidden_dim"],
        latent_dim=cfg["latent_dim"],
    )
    decoder_cfg = dict(
        type="gru_stochastic",
        latent_dim=cfg["latent_dim"],
        dec_hidden_dim=cfg["dec_hidden_dim"],
        num_proteins=cfg["num_proteins"],
        point_dim=cfg["point_dim"],
        delta_clip=cfg["delta_clip"],
        logvar_min=float(logvar_min),
        logvar_max=float(logvar_max),
    )
    return _model(cfg, _encoder_cfg(cfg), latent_cfg, decoder_cfg)


@register_model("var_gmm")
@register_model("v2_cnn_gmm")
def build_var_gmm(num_components: int = 7, gumbel_tau: float = 1.0,
                  eval_hard: bool = False, **overrides):
    """VAR-GMM. `var` encoder + decoder, K-component **full-covariance** mixture latent.

    Otherwise identical to `var`, so the standard training schedule applies
    unchanged.
    """
    cfg = {**_V1_DEFAULTS, **overrides}
    latent_cfg = _gmm_cfg(cfg, cfg["enc_hidden_dim"], num_components, gumbel_tau, eval_hard)
    return _model(cfg, _encoder_cfg(cfg), latent_cfg, _gru_cfg(cfg))


@register_model("var_sde")
@register_model("v4_cnn_gmm_mlp")
def build_var_sde(num_components: int = 7, gumbel_tau: float = 1.0,
                  eval_hard: bool = False,
                  mlp_hidden: int = 64, mlp_layers: int = 2,
                  output_scale: float = 1.0,
                  **overrides):
    """VAR-SDE. GMM latent, non-recurrent decoder, latent redrawn every step.

    Decoder: `Linear(latent_dim -> mlp_hidden) -> ReLU -> Linear(mlp_hidden -> N*D)`.
    No recurrence and no last-position input, so positions enter only via the
    residual integration `next = pbc(last + clamp(delta))`. The encoder runs
    once per window and the mixture it produces is then held fixed while a
    fresh `z` is drawn at each rollout step, so only the noise varies between
    integration steps.

    Steric repulsion and velocity continuity are dropped: both compare
    successive displacements, which carry no information once each step is
    sampled independently.
    """
    cfg = {**_V1_DEFAULTS, "lambda_repulse": 0.0, "lambda_vel": 0.0, **overrides}

    latent_cfg = _gmm_cfg(cfg, cfg["enc_hidden_dim"], num_components, gumbel_tau, eval_hard)
    decoder_cfg = dict(
        type="mlp",
        latent_dim=cfg["latent_dim"],
        hidden_dim=int(mlp_hidden),
        num_layers=int(mlp_layers),
        num_proteins=cfg["num_proteins"],
        point_dim=cfg["point_dim"],
        delta_clip=cfg["delta_clip"],
        output_scale=float(output_scale),
    )
    return _model(cfg, _encoder_cfg(cfg), latent_cfg, decoder_cfg,
                  per_step_latent=True)


@register_model("gat")
def build_gat(gat_hidden: int = 64, gat_heads: int = 4, gat_layers: int = 2,
              **overrides):
    """GAT baseline. `var` with graph attention in place of the CNN raster.

    Latent, decoder, losses and PBC handling are all unchanged, so the
    comparison against `var` isolates the spatial encoder. Operates on xy
    only: the proteins are a complete graph whose edges carry minimum-image
    displacements, with no z channel anywhere.
    """
    cfg = {**_V1_DEFAULTS, **overrides}
    latent_cfg = dict(
        type="gaussian_vae",
        in_dim=cfg["enc_hidden_dim"],
        latent_dim=cfg["latent_dim"],
    )
    encoder_cfg = _gat_encoder_cfg(
        cfg, gat_hidden=int(gat_hidden), gat_heads=int(gat_heads),
        gat_layers=int(gat_layers),
    )
    return _model(cfg, encoder_cfg, latent_cfg, _gru_cfg(cfg))


@register_model("v3_cnn_gmm_noctx")
def build_v3_cnn_gmm_noctx(num_components: int = 7, gumbel_tau: float = 1.0,
                           eval_hard: bool = False, **overrides):
    """`var_gmm` with the GRU's last-position bypass cut.

    Development ablation, not one of the five models in the paper. GRU input
    is `Linear(latent_dim -> N*D)(z)` broadcast across all decoder steps;
    positions only enter via the residual integration. The decoder cannot
    predict positions without going through the latent, which forces the
    encoder/latent stack to actually train.

    `beta` (KL weight) is left at the v1 default; pass `--no-kl` from
    train.py to set it to 0, which is the intended pairing.
    """
    cfg = {**_V1_DEFAULTS, **overrides}
    latent_cfg = _gmm_cfg(cfg, cfg["enc_hidden_dim"], num_components, gumbel_tau, eval_hard)
    return _model(cfg, _encoder_cfg(cfg), latent_cfg,
                  _gru_cfg(cfg, condition_input="latent"))
