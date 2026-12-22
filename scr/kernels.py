"""Kernels, HSGP basis sizes and the lengthscale estimate."""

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
C_MIN = 1.5


def _check(kernel):
    """Constants of a kernel."""
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {sorted(KERNELS)}, got {kernel!r}")
    return KERNELS[kernel]


def kernel_matrix(S1, S2=None, ell=0.5, kernel="matern32", jitter=0.0):
    """Kernel matrix between S1 and S2 (S1 if None)."""
    _check(kernel)
    S1 = np.asarray(S1, dtype=float)
    same = S2 is None
    S2 = S1 if same else np.asarray(S2, dtype=float)
    r2 = ((S1[:, None, :] - S2[None, :, :]) ** 2).sum(-1)
    if kernel == "se":
        K = np.exp(-0.5 * r2 / ell**2)
    else:
        nu = KERNELS[kernel]["nu"]
        a = math.sqrt(2.0 * nu) * np.sqrt(r2) / ell
        poly = 1.0 + a if nu == 1.5 else 1.0 + a + a**2 / 3.0
        K = poly * np.exp(-a)
    if same and jitter:
        K[np.arange(K.shape[0]), np.arange(K.shape[0])] += jitter
    return K


def spectral_density_2d(omega, ell, kernel="matern32"):
    """Spectral density of the kernel in two dimensions at frequency omega."""
    nu = _check(kernel)["nu"]
    omega = np.asarray(omega, dtype=float)
    if kernel == "se":
        return 2.0 * math.pi * ell**2 * np.exp(-0.5 * ell**2 * omega**2)
    const = 4.0 * math.pi * nu * (2.0 * nu) ** nu / ell ** (2.0 * nu)
    return const * (2.0 * nu / ell**2 + omega**2) ** (-(nu + 1.0))


def half_range(S):
    """Centre and half-range of the coordinates, per axis."""
    S = np.asarray(S, dtype=float)
    center = 0.5 * (S.max(0) + S.min(0))
    half = 0.5 * (S.max(0) - S.min(0))
    half[half <= 0] = 1.0
    return center, half


def hsgp_rules(S_half, ell, kernel="matern32"):
    """Smallest recommended c and m per axis for lengthscale ell."""
    p = _check(kernel)
    S_half = np.atleast_1d(np.asarray(S_half, dtype=float))
    c = np.maximum(p["k_c"] * ell / S_half, C_MIN)
    m = np.ceil(p["k_m"] * c * S_half / ell - 1e-9).astype(int)
    return c, m


def min_valid_lengthscale(S_half, c, m, kernel="matern32"):
    """Smallest lengthscale represented by m functions per axis at c."""
    p = _check(kernel)
    S_half = np.atleast_1d(np.asarray(S_half, dtype=float))
    return p["k_m"] * np.asarray(c, dtype=float) * S_half / np.asarray(m, dtype=float)


def smallest_lengthscale(S_half, kernel="matern32", max_m=30):
    """Smallest lengthscale that needs at most max_m functions per axis."""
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
    """Kernel correlation at distances h."""
    _check(kernel)
    h = np.asarray(h, dtype=float)
    if kernel == "se":
        return np.exp(-0.5 * (h / ell) ** 2)
    nu = KERNELS[kernel]["nu"]
    a = math.sqrt(2.0 * nu) * h / ell
    poly = 1.0 + a if nu == 1.5 else 1.0 + a + a**2 / 3.0
    return poly * np.exp(-a)


def tiled_covariances(Y, S, per_axis):
    """Ledoit-Wolf covariances on a grid of per_axis tiles per axis.

    Returns the tile centres and covariances. Tiles with too few spots are NaN.
    """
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
    """Correlation by lag, 1 - variogram / variance, for each entry of series.

    series: (G,) * d + (E,). Returns (max_lag, E).
    """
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
    """Mean distance between tile centres at each lag, (max_lag,)."""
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


TARGET_TILES = 60  # most tiles per axis
TILE_POINTS = 1  # spots per tile, as a multiple of p
TILE_WARN = 15  # warn below this many tiles per axis
TOP_FRAC = 0.05  # share of covariance entries averaged
RHO_FLOOR = 0.0  # stop at the first lag with correlation at or below this
N_GRID = 400  # lengthscales tried


def acf_lengthscale(Y, S, kernel="matern32"):
    """Estimate the lengthscale from local covariances.

    Fits the squared kernel to the correlation by lag of covariances computed on tiles.
    Y: (n, p). S: (n, d), d >= 2. Returns the lengthscale and the details of the fit.
    """
    _check(kernel)
    Y = np.asarray(Y, dtype=float)
    S = np.asarray(S, dtype=float)
    n, p = Y.shape
    d = S.shape[1]
    if d < 2:
        raise ValueError("acf_lengthscale expects d >= 2 coordinates")
    per_axis = min(TARGET_TILES, int((n / (TILE_POINTS * p)) ** (1.0 / d)))
    if per_axis < 3:
        raise ValueError(f"only {per_axis} tiles per axis; set a fixed length-scale")
    if per_axis < TILE_WARN:
        warnings.warn(f"acf length-scale from only {per_axis} tiles per axis")
    centres, cov = tiled_covariances(Y, S, per_axis)
    iu = np.triu_indices(p, 1)
    series = cov[..., iu[0], iu[1]]
    max_lag = min(per_axis - 2, 40)
    rho = grid_variograms(series, max_lag)
    d_h = grid_lag_distances(centres, max_lag)

    n_top = max(10, int(TOP_FRAC * rho.shape[1]))
    rank = np.nan_to_num(rho[: min(3, max_lag)].mean(axis=0), nan=-np.inf)
    top = np.argsort(rank)[-n_top:]
    rho_bar = rho[:, top].mean(axis=1)
    below = np.nonzero(rho_bar <= RHO_FLOOR)[0]
    cut = max(3, below[0]) if below.size else max_lag
    d_use, rho_use = d_h[:cut], rho_bar[:cut]

    span = float((S.max(axis=0) - S.min(axis=0)).max())
    grid = np.geomspace(d_h[0] / 4.0, 2.0 * span, N_GRID)
    sse = np.empty(N_GRID)
    lam = np.empty(N_GRID)
    for g, ell in enumerate(grid):
        acf = correlation_at(d_use, ell, kernel) ** 2
        lam[g] = np.clip((acf @ rho_use) / (acf @ acf), 1e-3, 1.0)
        sse[g] = np.sum((lam[g] * acf - rho_use) ** 2)
    best = int(np.argmin(sse))
    ell = float(grid[best])
    if best in (0, N_GRID - 1):
        warnings.warn(f"acf length-scale {ell:.3g} is at the edge of its grid")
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
