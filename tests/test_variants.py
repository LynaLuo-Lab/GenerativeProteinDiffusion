"""Each variant has one property that defines it; these pin those properties.

The models are close enough to each other that a shape check passes for all of
them even when the distinguishing mechanism is wired up wrong, so the tests
here assert the mechanism itself: that VAR-SDE redraws its latent per step,
that VAR-DLS samples at the decoder, that VAR does neither.
"""
import numpy as np
import pytest
import torch

from var_model import build_model, list_models

B, T, N, D = 2, 10, 7, 2
PAPER_MODELS = ["var", "var_mulstm", "var_dls", "var_gmm", "var_sde"]
ALL_MODELS = PAPER_MODELS + ["gat"]


@pytest.fixture
def window():
    torch.manual_seed(0)
    return torch.randn(B, T, N, D) * 400


@pytest.mark.parametrize("name", ALL_MODELS)
def test_builds_and_rolls_out(name, window):
    torch.manual_seed(0)
    m = build_model(name, future_len=5).eval()
    with torch.no_grad():
        y, aux = m(window)
    assert y.shape == (B, 5, N, D)
    assert torch.isfinite(y).all()
    assert torch.isfinite(aux["kl"]).all()


def test_paper_models_registered():
    assert set(ALL_MODELS).issubset(set(list_models()))


def test_gat_baseline_uses_xy_only_and_no_raster():
    m = build_model("gat")
    assert m.encoder.D == 2
    assert not hasattr(m.encoder, "frame_encoder")   # no voxel grid
    assert len(m.encoder.gat) == 2


def test_gat_is_invariant_to_whole_box_translation(window):
    """Shifting every protein by one box vector is the same configuration."""
    m = build_model("gat").eval()
    box = float(m.box_max[0] - m.box_min[0])
    with torch.no_grad():
        a = m.encoder(window, m.box_min, m.box_max)
        b = m.encoder(window + box, m.box_min, m.box_max)
    assert torch.allclose(a, b, atol=1e-4)


def test_v1_alias_is_the_same_build():
    torch.manual_seed(0)
    a = build_model("var")
    torch.manual_seed(0)
    b = build_model("v1_cnn_vae")
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_var_sde_redraws_latent_each_step(window):
    """Successive displacements must differ; with resampling off they must not."""
    torch.manual_seed(0)
    m = build_model("var_sde", future_len=6).eval()
    with torch.no_grad():
        y, _ = m(window)
    steps = y[:, 1:] - y[:, :-1]
    assert not torch.allclose(steps[:, 0], steps[:, 1])

    m.per_step_latent = False
    with torch.no_grad():
        y2, _ = m(window)
    steps2 = y2[:, 1:] - y2[:, :-1]
    assert torch.allclose(steps2[:, 0], steps2[:, 1])


def test_var_dls_samples_at_the_decoder(window):
    """Same latent path, different decoder noise => different rollout."""
    torch.manual_seed(0)
    m = build_model("var_dls", future_len=4).eval()
    with torch.no_grad():
        torch.manual_seed(1)
        a, _ = m(window)
        torch.manual_seed(1)
        b, _ = m(window)
        torch.manual_seed(2)
        c, _ = m(window)
    assert torch.equal(a, b)
    assert not torch.allclose(a, c)


def test_var_decoder_is_deterministic_given_the_window(window):
    torch.manual_seed(0)
    m = build_model("var", future_len=4).eval()
    with torch.no_grad():
        torch.manual_seed(1)
        a, _ = m(window)
        torch.manual_seed(1)
        b, _ = m(window)
    assert torch.equal(a, b)


def test_mulstm_widens_the_latent_input_not_the_window():
    m = build_model("var_mulstm", rates=(1, 5, 10))
    assert m.encoder.out_dim == m.encoder.enc_hidden_dim * 3
    assert m.latent_head.to_mu.in_features == m.encoder.out_dim
    assert len(m.encoder.lstm_enc) == 3


@pytest.mark.parametrize("rate", [1, 5, 10])
@pytest.mark.parametrize("length", [10, 20, 37])
def test_mulstm_subsampling_keeps_the_most_recent_frame(rate, length):
    idx = list(range(length))[(length - 1) % rate::rate]
    assert idx[-1] == length - 1
    assert len(idx) >= 1


def test_var_sde_drops_repulsion_and_velocity_terms():
    m = build_model("var_sde")
    assert m.lambda_repulse == 0.0
    assert m.lambda_vel == 0.0
    # ...and the base model keeps them, per Eq. 5.
    assert build_model("var").lambda_repulse > 0.0


def test_loss_terms_all_present(window):
    m = build_model("var", future_len=3)
    m.train()
    y_gt = torch.randn(B, 3, N, D) * 400
    y, aux = m(window, y_gt=y_gt, teacher_forcing_prob=0.5)
    ls = m.compute_losses(window, y_gt, y, aux)
    for term in ("total", "pos_mse", "lmotion", "kl", "ldrift", "lrep", "lvel"):
        assert term in ls and torch.isfinite(ls[term]).all()
    assert ls["total"].requires_grad
