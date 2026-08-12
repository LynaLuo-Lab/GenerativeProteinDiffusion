"""Metrics are checked against processes whose transport properties are known.

A metric that runs without error but is off by a factor is worse than one that
crashes, and nothing in a rollout tells you which you have. So each test here
feeds in a process with an analytic answer — free Brownian motion, ballistic
drift, a heavy-tailed walk — and checks the number that comes back.
"""
import numpy as np
import pytest

from var_model.metrics import (
    ensemble_tamsd,
    fit_alpha,
    fit_gaussian_sigma2,
    gaussian_van_hove,
    ngp,
    summarize,
    tamsd,
    unwrap,
    van_hove,
)

D_TRUE = 0.75
T, N = 20000, 16


@pytest.fixture(scope="module")
def brownian():
    rng = np.random.default_rng(0)
    step = rng.normal(0.0, np.sqrt(2 * D_TRUE), size=(T - 1, N, 2))
    return np.concatenate([np.zeros((1, N, 2)), np.cumsum(step, axis=0)])


def test_brownian_exponent_is_one(brownian):
    ens = ensemble_tamsd(brownian)
    fit = fit_alpha(ens["lags"], ens["tamsd"])
    assert fit["alpha"] == pytest.approx(1.0, abs=0.05)


def test_brownian_diffusion_coefficient(brownian):
    """<r^2(tau)> = 4 D tau in 2D."""
    ens = ensemble_tamsd(brownian)
    for i, lag in enumerate(ens["lags"]):
        if 20 <= lag <= 500:
            assert ens["tamsd"][i] / (4 * lag) == pytest.approx(D_TRUE, rel=0.1)


def test_ballistic_exponent_is_two():
    t = np.arange(T)[:, None, None]
    ballistic = np.repeat(t * np.array([0.3, 0.4]), 4, axis=1).astype(float)
    ens = ensemble_tamsd(ballistic)
    assert fit_alpha(ens["lags"], ens["tamsd"])["alpha"] == pytest.approx(2.0, abs=1e-3)


def test_ngp_vanishes_for_gaussian_displacements(brownian):
    assert ngp(brownian, 100) == pytest.approx(0.0, abs=0.02)


def test_ngp_positive_for_heavy_tails():
    rng = np.random.default_rng(1)
    walk = np.concatenate([
        np.zeros((1, N, 2)),
        np.cumsum(rng.standard_t(3, size=(T - 1, N, 2)), axis=0),
    ])
    assert ngp(walk, 10) > 0.5


def test_van_hove_is_radially_normalized(brownian):
    vh = van_hove(brownian, 100, bins=80)
    integral = np.trapezoid(2 * np.pi * vh["r"] * vh["gs"], vh["r"])
    assert integral == pytest.approx(1.0, abs=0.02)


def test_van_hove_matches_gaussian_for_brownian(brownian):
    vh = van_hove(brownian, 100, bins=80)
    ref = gaussian_van_hove(vh["r"], vh["sigma2_moment"])
    m = vh["gs"] > 0
    rel = np.abs(vh["gs"][m] - ref[m]) / ref[m]
    assert np.median(rel) < 0.1


def test_moment_and_fitted_sigma2_agree_when_gaussian(brownian):
    vh = van_hove(brownian, 100, bins=80)
    assert vh["sigma2"] == pytest.approx(vh["sigma2_moment"], rel=0.1)
    # 2D Brownian: per-component variance is 2*D*lag.
    assert vh["sigma2_moment"] == pytest.approx(2 * D_TRUE * 100, rel=0.1)


def test_fitted_sigma2_exceeds_moment_when_tails_are_suppressed():
    """A truncated (confined) walk fits a wider Gaussian than its own variance."""
    rng = np.random.default_rng(2)
    r = np.abs(rng.normal(0, 1, size=200000))
    r = r[r < 1.5]                                   # chop the tail
    theta = rng.uniform(0, 2 * np.pi, size=r.size)
    d = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=-1)
    counts, edges = np.histogram(np.linalg.norm(d, axis=-1), bins=60, density=True)
    centres = 0.5 * (edges[1:] + edges[:-1])
    gs = np.where(centres > 0, counts / (2 * np.pi * centres), 0.0)
    assert fit_gaussian_sigma2(centres, gs) > d.var(axis=0).mean()


def test_unwrap_inverts_periodic_wrapping(brownian):
    box = 60.0
    sub = brownian[:4000]
    back = unwrap(np.remainder(sub, box), box)
    assert np.allclose(back - back[0], sub - sub[0], atol=1e-8)


def test_unwrap_is_a_noop_on_unwrapped_input():
    rng = np.random.default_rng(3)
    small = np.cumsum(rng.normal(0, 0.01, size=(500, 4, 2)), axis=0)
    assert np.allclose(unwrap(small, 1000.0), small)


def test_tamsd_shape_and_positivity(brownian):
    lags = np.array([1, 10, 100])
    out = tamsd(brownian, lags)
    assert out.shape == (3, N)
    assert (out > 0).all()
    assert (out[2] > out[0]).all()


def test_summarize_reports_every_requested_lag(brownian):
    s = summarize(brownian, box=None, lags=(10, 100, 1000))
    assert s["lags"] == [10, 100, 1000]
    for lag in s["lags"]:
        assert lag in s["sigma2"] and lag in s["ngp"] and lag in s["van_hove"]
    assert s["alpha"]["alpha"] == pytest.approx(1.0, abs=0.05)


def test_displacement_lag_bounds(brownian):
    with pytest.raises(ValueError):
        van_hove(brownian, 0)
    with pytest.raises(ValueError):
        van_hove(brownian, len(brownian))
