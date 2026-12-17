"""Stationary kernels, the sizing of the HSGP basis and the data-based
lengthscale.

Sizing follows Riutort-Mayol et al. (2023, Sect. 4.3.1), per axis d, with S_d
the half-range of the coordinates and the box [-c_d S_d, c_d S_d]:

    m_d >= k_m c_d / (ell / S_d),  c_d >= max(k_c ell / S_d, 1.5)

    se        k_m = 1.75   k_c = 3.2   (eqs. 18-19)
    matern52  k_m = 2.65   k_c = 4.1   (eqs. 20-21)
    matern32  k_m = 3.42   k_c = 4.5   (eqs. 22-23)

The paper's floor for c is 1.2 and is raised to C_MIN = 1.5 here. The basis is zero
on the boundary of the box, so the prior variance is lowest at the outermost spots;
a larger c raises it."""

import math
import warnings

import numpy as np
from sklearn.covariance import LedoitWolf

__all__ = [
    "KERNELS",
    "C_MIN",
    "kernel_matrix",
    "spectral_density_2d",
    "half_range",
    "hsgp_rules",
    "min_valid_lengthscale",
    "lengthscale_diagnostic",
    "smallest_lengthscale",
    "correlation_at",
    "tiled_covariances",
    "grid_variograms",
    "grid_lag_distances",
    "acf_lengthscale",
]

KERNELS = {
    "se": dict(nu=math.inf, k_m=1.75, k_c=3.2),
    "matern52": dict(nu=2.5, k_m=2.65, k_c=4.1),
    "matern32": dict(nu=1.5, k_m=3.42, k_c=4.5),
}
# The paper's floor for c is 1.2. In 2D that loses up to 0.50 of the matern52 prior
# variance at the corners of the data (near ell / S = 0.3); 1.5 loses up to 0.09.
C_MIN = 1.5


def _check(kernel):
    """The constants of a kernel; reject unknown names."""
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {sorted(KERNELS)}, got {kernel!r}")
    return KERNELS[kernel]


def kernel_matrix(S1, S2=None, ell=0.5, kernel="matern32", sigma2=1.0, jitter=0.0):
    """K(S1, S2), with r the distance between spots:

    se        sigma2 exp(-r^2 / (2 ell^2))
    matern32  sigma2 (1 + a) exp(-a),            a = sqrt(3) r / ell
    matern52  sigma2 (1 + a + a^2 / 3) exp(-a),  a = sqrt(5) r / ell"""
    _check(kernel)
    S1 = np.asarray(S1, dtype=float)
    same = S2 is None
    S2 = S1 if same else np.asarray(S2, dtype=float)
    r2 = ((S1[:, None, :] - S2[None, :, :]) ** 2).sum(-1)
    if kernel == "se":
        K = sigma2 * np.exp(-0.5 * r2 / ell**2)
    else:
        nu = KERNELS[kernel]["nu"]
        a = math.sqrt(2.0 * nu) * np.sqrt(r2) / ell
        poly = 1.0 + a if nu == 1.5 else 1.0 + a + a**2 / 3.0
        K = sigma2 * poly * np.exp(-a)
    if same and jitter:
        K[np.arange(K.shape[0]), np.arange(K.shape[0])] += jitter
    return K


def spectral_density_2d(omega, ell, kernel="matern32", sigma2=1.0):
    """Spectral density at |omega| in 2D (Riutort-Mayol et al., 2023, eqs. 1-3):

    se      sigma2 2 pi ell^2 exp(-ell^2 omega^2 / 2)
    Matern  sigma2 4 pi nu (2 nu)^nu ell^{-2 nu} (2 nu / ell^2 + omega^2)^{-(nu + 1)}"""
    nu = _check(kernel)["nu"]
    omega = np.asarray(omega, dtype=float)
    if kernel == "se":
        return sigma2 * 2.0 * math.pi * ell**2 * np.exp(-0.5 * ell**2 * omega**2)
    const = sigma2 * 4.0 * math.pi * nu * (2.0 * nu) ** nu / ell ** (2.0 * nu)
    return const * (2.0 * nu / ell**2 + omega**2) ** (-(nu + 1.0))


def half_range(S):
    """The centre of the coordinates and their half-range S_d, per axis."""
    S = np.asarray(S, dtype=float)
    center = 0.5 * (S.max(0) + S.min(0))
    half = 0.5 * (S.max(0) - S.min(0))
    half[half <= 0] = 1.0
    return center, half


def hsgp_rules(S_half, ell, kernel="matern32"):
    """The minimum c and m per axis at this lengthscale:
    c_d = max(k_c ell / S_d, 1.5), m_d = ceil(k_m c_d S_d / ell)."""
    p = _check(kernel)
    S_half = np.atleast_1d(np.asarray(S_half, dtype=float))
    c = np.maximum(p["k_c"] * ell / S_half, C_MIN)
    m = np.ceil(p["k_m"] * c * S_half / ell - 1e-9).astype(int)
    return c, m


def min_valid_lengthscale(S_half, c, m, kernel="matern32"):
    """The smallest lengthscale m_d functions represent at c_d: k_m c_d S_d / m_d."""
    p = _check(kernel)
    S_half = np.atleast_1d(np.asarray(S_half, dtype=float))
    return p["k_m"] * np.asarray(c, dtype=float) * S_half / np.asarray(m, dtype=float)


def lengthscale_diagnostic(ell, S_half, c, m, kernel="matern32", tol=0.01):
    """Whether ell / S_d + tol >= k_m c_d / m_d on every axis (Sect. 4.5). It
    checks m given c, not c itself."""
    S_half = np.atleast_1d(np.asarray(S_half, dtype=float))
    ell_min = min_valid_lengthscale(S_half, c, m, kernel)
    return bool(np.all(ell / S_half + tol >= ell_min / S_half))


def smallest_lengthscale(S_half, kernel="matern32", max_m=30):
    """The smallest lengthscale whose m_d is at most max_m on every axis."""
    S_half = np.atleast_1d(np.asarray(S_half, dtype=float))
    lo, hi = 1e-6 * S_half.max(), 10.0 * S_half.max()
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.all(hsgp_rules(S_half, mid, kernel)[1] <= max_m):
            hi = mid
        else:
            lo = mid
    return hi


def correlation_at(h, ell, kernel="matern32"):
    """The kernel's correlation at distances h."""
    _check(kernel)
    h = np.asarray(h, dtype=float)
    if kernel == "se":
        return np.exp(-0.5 * (h / ell) ** 2)
    nu = KERNELS[kernel]["nu"]
    a = math.sqrt(2.0 * nu) * h / ell
    poly = 1.0 + a if nu == 1.5 else 1.0 + a + a**2 / 3.0
    return poly * np.exp(-a)


def tiled_covariances(Y, S, per_axis):
    """Ledoit-Wolf covariances about zero on a per_axis^d grid of tiles, each axis
    cut at its quantiles: tile centres (per_axis,) * d + (d,) and matrices
    (per_axis,) * d + (p, p). Tiles with fewer than p / 2 spots (at the border of an
    irregular section) are NaN."""
    Y = np.asarray(Y, dtype=float)
    S = np.asarray(S, dtype=float)
    n, d = S.shape
    p = Y.shape[1]
    least = p / 2
    shape = (per_axis,) * d
    index = np.empty((n, d), dtype=int)
    for a in range(d):
        edges = np.quantile(S[:, a], np.linspace(0.0, 1.0, per_axis + 1))
        index[:, a] = np.clip(
            np.searchsorted(edges, S[:, a], side="right") - 1, 0, per_axis - 1
        )
    tile = np.ravel_multi_index(index.T, shape)
    counts = np.bincount(tile, minlength=per_axis**d)
    if (counts >= least).mean() < 0.5:
        raise ValueError(
            f"fewer than half of the {per_axis}^{d} tiles have {least:g} spots"
        )
    order = np.argsort(tile, kind="stable")
    centres = np.full((per_axis**d, d), np.nan)
    cov = np.full((per_axis**d, p, p), np.nan)
    for t, idx in enumerate(np.split(order, np.cumsum(counts)[:-1])):
        if len(idx) < least:
            continue
        centres[t] = S[idx].mean(axis=0)
        cov[t] = LedoitWolf(assume_centered=True).fit(Y[idx]).covariance_
    return centres.reshape(shape + (d,)), cov.reshape(shape + (p, p))


def grid_variograms(series, max_lag):
    """rho(h) = 1 - gamma(h) / var for each entry, gamma(h) the variogram over tiles
    h apart along an axis (Cressie, 1993, Sect. 2.4), over pairs of non-NaN tiles.
    series: (G,) * d + (E,); returns (max_lag, E)."""
    d = series.ndim - 1
    tiles = tuple(range(d))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        var = (
            sum(
                np.nanmean(
                    (series - np.nanmean(series, axis=a, keepdims=True)) ** 2,
                    axis=tiles,
                )
                for a in range(d)
            )
            / d
        )
        rho = np.empty((max_lag, series.shape[-1]))
        for h in range(1, max_lag + 1):
            gamma = 0.0
            for a in range(d):
                n_a = series.shape[a]
                diff = np.take(series, np.arange(h, n_a), axis=a) - np.take(
                    series, np.arange(n_a - h), axis=a
                )
                gamma = gamma + np.nanmean(diff**2, axis=tiles) / 2.0
            rho[h - 1] = 1.0 - (gamma / d) / np.maximum(var, 1e-30)
    return rho


def grid_lag_distances(centres, max_lag):
    """Mean distance between tile centres h apart along an axis."""
    d = centres.ndim - 1
    out = np.empty(max_lag)
    for h in range(1, max_lag + 1):
        gaps = []
        for a in range(d):
            n_a = centres.shape[a]
            diff = np.take(centres, np.arange(h, n_a), axis=a) - np.take(
                centres, np.arange(n_a - h), axis=a
            )
            gaps.append(np.sqrt((diff**2).sum(axis=-1)).ravel())
        out[h - 1] = np.nanmean(np.concatenate(gaps))
    return out


def acf_lengthscale(
    Y,
    S,
    kernel="matern32",
    *,
    target_tiles=60,
    tile_points=1,
    tile_warn=15,
    top_frac=0.05,
    rho_floor=0.0,
    n_grid=400,
    return_details=False,
):
    """The lengthscale ell minimizing sum_h (lam k(d_h; ell)^2 - rho(h))^2, lam
    profiled out (after Fox and Dunson, 2015, Appendix C).

    rho(h) is the correlation by lag of local covariances on tiles of about
    tile_points p spots, averaged over the top_frac most correlated entries and kept
    up to the first lag at or below rho_floor. The kernel enters squared because
    Sigma(s) is quadratic in the GP fields; lam < 1 absorbs the estimation noise.
    The covariances are not inverted, so tiles of p spots are enough; larger tiles
    leave too few lags at small n.

    Y: (n, p), S: (n, d) with d >= 2. return_details=True also returns the fit."""
    _check(kernel)
    Y = np.asarray(Y, dtype=float)
    S = np.asarray(S, dtype=float)
    n, p = Y.shape
    d = S.shape[1]
    if d < 2:
        raise ValueError("acf_lengthscale expects d >= 2 coordinates")
    per_axis = min(target_tiles, int((n / (tile_points * p)) ** (1.0 / d)))
    if per_axis < 3:
        raise ValueError(f"only {per_axis} tiles per axis; set a fixed length-scale")
    if per_axis < tile_warn:
        warnings.warn(f"acf length-scale from only {per_axis} tiles per axis")
    centres, cov = tiled_covariances(Y, S, per_axis)
    iu = np.triu_indices(p, 1)
    series = cov[..., iu[0], iu[1]]
    max_lag = min(per_axis - 2, 40)
    rho = grid_variograms(series, max_lag)
    d_h = grid_lag_distances(centres, max_lag)

    n_top = max(10, int(top_frac * rho.shape[1]))
    rank = np.nan_to_num(rho[: min(3, max_lag)].mean(axis=0), nan=-np.inf)
    top = np.argsort(rank)[-n_top:]
    rho_bar = rho[:, top].mean(axis=1)
    below = np.nonzero(rho_bar <= rho_floor)[0]
    cut = max(3, below[0]) if below.size else max_lag
    d_use, rho_use = d_h[:cut], rho_bar[:cut]

    span = float((S.max(axis=0) - S.min(axis=0)).max())
    grid = np.geomspace(d_h[0] / 4.0, 2.0 * span, n_grid)
    sse = np.empty(n_grid)
    lam = np.empty(n_grid)
    for g, ell in enumerate(grid):
        acf = correlation_at(d_use, ell, kernel) ** 2
        lam[g] = np.clip((acf @ rho_use) / (acf @ acf), 1e-3, 1.0)
        sse[g] = np.sum((lam[g] * acf - rho_use) ** 2)
    best = int(np.argmin(sse))
    ell = float(grid[best])
    if best in (0, n_grid - 1):
        warnings.warn(f"acf length-scale {ell:.3g} is at the edge of its grid")
    if not return_details:
        return ell
    return ell, dict(
        lags=d_use,
        rho=rho_use,
        fitted=lam[best] * correlation_at(d_use, ell, kernel) ** 2,
        lam=float(lam[best]),
        tiles_per_axis=per_axis,
        n_lags=int(cut),
        rho_all_lags=rho_bar,
        lags_all=d_h,
    )
