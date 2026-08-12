"""Transport metrics for predicted and ground-truth trajectories.

Pure NumPy, no torch and no model imports, so the VAR family and the two
external baselines can all be scored by the same code path — the comparison
in the paper is only meaningful if the procedure is identical across models.

Every function takes positions shaped `(T, N, D)`: T frames, N proteins,
D = 2 spatial dimensions. Coordinates must be **unwrapped** first; a
trajectory that has been wrapped into the periodic box registers a
box-length jump as a real displacement and inflates every metric here.
Use `unwrap` for that.

    pos  = unwrap(wrapped_pos, box=344.03)
    lags = np.array([100, 500, 1000, 2000])
    msd  = ensemble_tamsd(pos)
    a    = fit_alpha(msd["lags"], msd["tamsd"])
"""
import numpy as np


def unwrap(pos, box):
    """Undo periodic wrapping by accumulating minimum-image displacements.

    `box` is a scalar or a per-axis array of box lengths. The first frame is
    left where it is; every later frame is placed at the nearest image of its
    predecessor, which is the correct reconstruction as long as no protein
    actually moves more than half a box length between consecutive frames.
    """
    pos = np.asarray(pos, dtype=np.float64)
    box = np.broadcast_to(np.asarray(box, dtype=np.float64), (pos.shape[-1],))

    d = np.diff(pos, axis=0)
    d -= box * np.round(d / box)
    out = np.empty_like(pos)
    out[0] = pos[0]
    out[1:] = pos[0] + np.cumsum(d, axis=0)
    return out


def displacements(pos, lag):
    """All displacement vectors at a given lag, over every particle and time origin.

    Returns `(n_origins * N, D)`.
    """
    pos = np.asarray(pos, dtype=np.float64)
    if not 0 < lag < pos.shape[0]:
        raise ValueError(f"lag must be in (0, {pos.shape[0]}), got {lag}")
    d = pos[lag:] - pos[:-lag]
    return d.reshape(-1, d.shape[-1])


def tamsd(pos, lags=None):
    """Time-averaged MSD per particle (SI Eq. 14).

    For each particle, the squared displacement is averaged over all time
    origins at each lag. Returns `(len(lags), N)`.
    """
    pos = np.asarray(pos, dtype=np.float64)
    T = pos.shape[0]
    lags = _default_lags(T) if lags is None else np.asarray(lags, dtype=int)

    out = np.empty((len(lags), pos.shape[1]), dtype=np.float64)
    for i, lag in enumerate(lags):
        d = pos[lag:] - pos[:-lag]                      # (T-lag, N, D)
        out[i] = (d ** 2).sum(axis=-1).mean(axis=0)
    return out


def ensemble_tamsd(pos, lags=None):
    """TAMSD averaged over particles, with the per-particle spread kept.

    Returns a dict of `lags`, `tamsd` (particle-averaged), and `sem` (standard
    error over particles at each lag).
    """
    pos = np.asarray(pos, dtype=np.float64)
    lags = _default_lags(pos.shape[0]) if lags is None else np.asarray(lags, dtype=int)
    per = tamsd(pos, lags)
    n = per.shape[1]
    return {
        "lags": lags,
        "tamsd": per.mean(axis=1),
        "sem": per.std(axis=1, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(len(lags)),
        "per_particle": per,
    }


def fit_alpha(lags, msd, dt=1.0):
    """Fit <r^2(tau)> = K_alpha * tau^alpha; return alpha, K_alpha and their SEMs.

    Least squares on log(msd) against log(tau). Non-positive entries are
    dropped rather than clamped: a zero MSD means that lag carried no signal,
    and pulling it up to an epsilon would bias the slope.
    """
    lags = np.asarray(lags, dtype=np.float64) * float(dt)
    msd = np.asarray(msd, dtype=np.float64)
    ok = (lags > 0) & (msd > 0) & np.isfinite(msd)
    if ok.sum() < 2:
        raise ValueError("need at least two positive (lag, msd) pairs to fit")

    coef, cov = np.polyfit(np.log(lags[ok]), np.log(msd[ok]), 1, cov=True)
    alpha, log_k = coef
    return {
        "alpha": float(alpha),
        "alpha_sem": float(np.sqrt(cov[0, 0])),
        "K_alpha": float(np.exp(log_k)),
        "n_points": int(ok.sum()),
    }


def van_hove(pos, lag, bins=100, r_max=None):
    """Self Van Hove function G_s(r, dt) (SI Eq. 15).

    Normalized radially, so that `integral 2*pi*r*G_s(r) dr = 1`. Returns the
    bin centres `r`, the density `G_s`, and the per-component variance
    `sigma2` of the underlying displacements.
    """
    d = displacements(pos, lag)
    r = np.linalg.norm(d, axis=-1)
    r_max = float(r.max()) if r_max is None else float(r_max)
    if r_max <= 0:
        raise ValueError("all displacements are zero; nothing to histogram")

    counts, edges = np.histogram(r, bins=bins, range=(0.0, r_max), density=True)
    centres = 0.5 * (edges[1:] + edges[:-1])

    # density=True normalizes over r; G_s carries the 2*pi*r Jacobian.
    with np.errstate(divide="ignore", invalid="ignore"):
        gs = np.where(centres > 0, counts / (2.0 * np.pi * centres), 0.0)

    return {
        "r": centres,
        "gs": gs,
        "sigma2": fit_gaussian_sigma2(centres, gs),
        "sigma2_moment": float(d.var(axis=0).mean()),
        "lag": int(lag),
    }


def fit_gaussian_sigma2(r, gs, min_density=None):
    """Variance of the Gaussian (Eq. 17) that best fits a measured G_s.

    Eq. 17 has one free parameter, so taking logs makes it linear:
    `ln G_s = -ln(2 pi sigma^2) - r^2 / (2 sigma^2)`, i.e. a straight line in
    `r^2` whose slope alone fixes sigma^2. Fitting in log space weights the
    tails the way the log-axis figures in the paper read them.

    This is deliberately not the moment estimate. The two agree while the
    displacements are Gaussian and separate once they are not, which is the
    effect being measured — a distribution with suppressed tails fits a wider
    Gaussian than its own variance.
    """
    r = np.asarray(r, dtype=np.float64)
    gs = np.asarray(gs, dtype=np.float64)

    ok = np.isfinite(gs) & (gs > 0) & (r > 0)
    if min_density is not None:
        ok &= gs >= min_density
    if ok.sum() < 3:
        return float("nan")

    slope = np.polyfit(r[ok] ** 2, np.log(gs[ok]), 1)[0]
    if slope >= 0:
        return float("nan")
    return float(-1.0 / (2.0 * slope))


def gaussian_van_hove(r, sigma2):
    """Gaussian reference G_s(r) = exp(-r^2 / 2 sigma^2) / (2 pi sigma^2) (SI Eq. 17).

    `sigma2` is the per-component displacement variance, so <r^2> = 2*sigma2
    in two dimensions. This is the curve the measured Van Hove is compared
    against; deviation above it at large r is the "broader tails" reading,
    below it "suppressed tails".
    """
    r = np.asarray(r, dtype=np.float64)
    sigma2 = float(sigma2)
    if sigma2 <= 0:
        raise ValueError(f"sigma2 must be positive, got {sigma2}")
    return np.exp(-(r ** 2) / (2.0 * sigma2)) / (2.0 * np.pi * sigma2)


def ngp(pos, lag):
    """Non-Gaussian parameter alpha_2(dt) in 2D (SI Eq. 16).

    Zero for a Gaussian displacement process, positive for heavier tails,
    negative for narrower (confined) ones.
    """
    d = displacements(pos, lag)
    r2 = (d ** 2).sum(axis=-1)
    m2 = r2.mean()
    if m2 <= 0:
        return 0.0
    return float((r2 ** 2).mean() / (2.0 * m2 ** 2) - 1.0)


def ngp_curve(pos, lags=None):
    """NGP across lags. Returns dict of `lags` and `ngp`."""
    lags = _default_lags(np.asarray(pos).shape[0]) if lags is None \
        else np.asarray(lags, dtype=int)
    return {"lags": lags, "ngp": np.array([ngp(pos, int(l)) for l in lags])}


def summarize(pos, box=None, lags=(100, 500, 1000, 2000), fit_lags=None, dt=1.0):
    """Everything the paper reports for one trajectory set, in one call.

    Pass `box` to unwrap first. `lags` selects the Van Hove / NGP lags quoted
    in Table 1; `fit_lags` selects the lags used for the anomalous-exponent
    fit and defaults to a log-spaced sweep over the whole trajectory.
    """
    pos = np.asarray(pos, dtype=np.float64)
    if box is not None:
        pos = unwrap(pos, box)

    lags = [int(l) for l in lags if 0 < int(l) < pos.shape[0]]
    ens = ensemble_tamsd(pos, _default_lags(pos.shape[0]) if fit_lags is None
                         else np.asarray(fit_lags, dtype=int))

    vh = {lag: van_hove(pos, lag) for lag in lags}
    return {
        "n_frames": int(pos.shape[0]),
        "n_particles": int(pos.shape[1]),
        "lags": lags,
        "sigma2": {lag: vh[lag]["sigma2"] for lag in lags},
        "ngp": {lag: ngp(pos, lag) for lag in lags},
        "van_hove": vh,
        "tamsd": ens,
        "alpha": fit_alpha(ens["lags"], ens["tamsd"], dt=dt),
    }


def _default_lags(T, n=60):
    """Log-spaced lags spanning 1 .. T//4, deduplicated.

    Capped at a quarter of the trajectory because TAMSD at large lag averages
    over few origins and the estimator gets too noisy to fit through.
    """
    hi = max(2, T // 4)
    return np.unique(np.geomspace(1, hi, num=n).astype(int))
