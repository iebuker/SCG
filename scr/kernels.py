"""Stationary kernels with closed-form spectral densities, and the HSGP rules.

Kernels: squared exponential (``"se"``), Matern 3/2 (``"matern32"``) and
Matern 5/2 (``"matern52"``), isotropic in 2D with length-scale ``ell`` and
marginal variance ``sigma2``.

The rules for the boundary factor ``c`` and the number of basis functions
``m`` follow Riutort-Mayol, Burkner, Andersen, Solin and Vehtari (2023),
"Practical Hilbert space approximate Bayesian Gaussian processes for
probabilistic programming", Statistics and Computing (arXiv:2004.11408),
Section 4.3.1, applied per input dimension d with ``S_d`` the half-range of
the (centred) coordinates and the box ``[-L_d, L_d]``, ``L_d = c_d S_d``:

    kernel       m_d = k_m c_d / (ell / S_d)     c_d >= k_c ell / S_d  and  c_d >= 1.2
    se           k_m = 1.75                      k_c = 3.2      (eqs 18-19)
    matern52     k_m = 2.65                      k_c = 4.1      (eqs 20-21)
    matern32     k_m = 3.42                      k_c = 4.5      (eqs 22-23)

Read the other way, the same equations give the smallest length-scale that
basis functions ``m_d`` with boundary factor ``c_d`` can represent,
``ell_min = k_m c_d S_d / m_d`` (Section 4.5).

Edge margin. The paper's minimum ``c`` is calibrated on the covariance
function as a whole (eq. 17). In 2D with spots reaching the edge of the
data, it can leave a sizeable loss of prior variance at the outermost spots
(up to ~0.6 of the variance for some length-scales), because the Dirichlet
boundary sits within one length-scale of them. ``hsgp_rules`` therefore also
requires, by default, a margin of ``edge_margin`` length-scales between the
data and the boundary, ``c_d >= 1 + edge_margin * ell / S_d``; with the
default of 2 the loss stays below ~0.04 for all three kernels. ``m_d`` still
follows the paper's relation ``m_d = k_m c_d / (ell / S_d)`` for the larger
``c_d``. Set ``edge_margin=None`` for the paper's minimum.
"""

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
C_MIN = 1.2


def _check(kernel):
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {sorted(KERNELS)}, got {kernel!r}")
    return KERNELS[kernel]


def kernel_matrix(S1, S2=None, ell=0.5, kernel="matern52", sigma2=1.0, jitter=0.0):
    """Exact kernel matrix between two sets of locations (NumPy).

    se:        sigma2 * exp(-r^2 / (2 ell^2))
    matern32:  sigma2 * (1 + a) exp(-a),              a = sqrt(3) r / ell
    matern52:  sigma2 * (1 + a + a^2 / 3) exp(-a),    a = sqrt(5) r / ell

    ``jitter`` is added to the diagonal when ``S2`` is ``None``.
    """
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


def spectral_density_2d(omega, ell, kernel="matern52", sigma2=1.0):
    """Isotropic 2D spectral density at angular frequency ``|omega|``.

    se:     sigma2 * 2 pi ell^2 * exp(-ell^2 omega^2 / 2)
    Matern: sigma2 * 4 pi nu (2 nu)^nu / ell^(2 nu) * (2 nu / ell^2 + omega^2)^-(nu + 1)

    These are the D = 2 cases of eqs (1)-(3) of Riutort-Mayol et al., normalised
    so that k(0) = sigma2.
    """
    nu = _check(kernel)["nu"]
    omega = np.asarray(omega, dtype=float)
    if kernel == "se":
        return sigma2 * 2.0 * math.pi * ell**2 * np.exp(-0.5 * ell**2 * omega**2)
    const = sigma2 * 4.0 * math.pi * nu * (2.0 * nu) ** nu / ell ** (2.0 * nu)
    return const * (2.0 * nu / ell**2 + omega**2) ** (-(nu + 1.0))


def half_range(S):
    """Centre and per-dimension half-range ``S_d`` of the coordinates."""
    S = np.asarray(S, dtype=float)
    center = 0.5 * (S.max(0) + S.min(0))
    half = 0.5 * (S.max(0) - S.min(0))
    half[half <= 0] = 1.0
    return center, half


def hsgp_rules(S_half, ell, kernel="matern52", edge_margin=2.0):
    """Boundary factors and numbers of basis functions per dimension.

    Returns ``(c, m)``, arrays over dimensions with
    ``c_d = max(k_c ell / S_d, 1.2, 1 + edge_margin ell / S_d)`` (the last term
    omitted when ``edge_margin`` is ``None``) and
    ``m_d = ceil(k_m c_d S_d / ell)``.
    """
    p = _check(kernel)
    S_half = np.atleast_1d(np.asarray(S_half, dtype=float))
    c = np.maximum(p["k_c"] * ell / S_half, C_MIN)
    if edge_margin is not None:
        c = np.maximum(c, 1.0 + edge_margin * ell / S_half)
    m = np.ceil(p["k_m"] * c * S_half / ell - 1e-9).astype(int)
    return c, m


def min_valid_lengthscale(S_half, c, m, kernel="matern52"):
    """Smallest length-scale that ``m_d`` basis functions with factor ``c_d``
    represent accurately, per dimension: ``k_m c_d S_d / m_d``."""
    p = _check(kernel)
    S_half = np.atleast_1d(np.asarray(S_half, dtype=float))
    return p["k_m"] * np.asarray(c, dtype=float) * S_half / np.asarray(m, dtype=float)


def lengthscale_diagnostic(ell, S_half, c, m, kernel="matern52", tol=0.01):
    """Section 4.5 diagnostic: ``ell / S_d + tol >= ell_min_d / S_d`` for all d."""
    S_half = np.atleast_1d(np.asarray(S_half, dtype=float))
    ell_min = min_valid_lengthscale(S_half, c, m, kernel)
    return bool(np.all(ell / S_half + tol >= ell_min / S_half))


def smallest_lengthscale(S_half, kernel="matern52", max_m=30, edge_margin=2.0):
    """Smallest length-scale whose rule-based ``m_d`` is at most ``max_m`` in
    every dimension (bisection on :func:`hsgp_rules`)."""
    S_half = np.atleast_1d(np.asarray(S_half, dtype=float))
    lo, hi = 1e-6 * S_half.max(), 10.0 * S_half.max()
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.all(hsgp_rules(S_half, mid, kernel, edge_margin)[1] <= max_m):
            hi = mid
        else:
            lo = mid
    return hi


def correlation_at(h, ell, kernel="matern52"):
    """Kernel correlation at distances ``h`` (unit variance)."""
    _check(kernel)
    h = np.asarray(h, dtype=float)
    if kernel == "se":
        return np.exp(-0.5 * (h / ell) ** 2)
    nu = KERNELS[kernel]["nu"]
    a = math.sqrt(2.0 * nu) * h / ell
    poly = 1.0 + a if nu == 1.5 else 1.0 + a + a**2 / 3.0
    return poly * np.exp(-a)


def tiled_covariances(Y, S, per_axis):
    """Ledoit-Wolf covariance matrices of ``Y`` on a ``per_axis ** d`` grid of
    tiles, each axis of ``S`` cut at its quantiles.

    Covariances are taken about zero (``assume_centered=True``), as in SCR,
    whose model has mean zero; nothing is subtracted tile by tile. Tiles with
    fewer than ``p`` points (for example outside an irregular tissue section)
    are NaN.

    Returns tile centres, shape ``(per_axis,) * d + (d,)``, and covariances,
    shape ``(per_axis,) * d + (p, p)``.
    """
    Y = np.asarray(Y, dtype=float)
    S = np.asarray(S, dtype=float)
    n, d = S.shape
    p = Y.shape[1]
    shape = (per_axis,) * d
    index = np.empty((n, d), dtype=int)
    for a in range(d):
        edges = np.quantile(S[:, a], np.linspace(0.0, 1.0, per_axis + 1))
        index[:, a] = np.clip(np.searchsorted(edges, S[:, a], side="right") - 1, 0, per_axis - 1)
    tile = np.ravel_multi_index(index.T, shape)
    counts = np.bincount(tile, minlength=per_axis**d)
    if (counts >= p).mean() < 0.5:
        raise ValueError(f"fewer than half of the {per_axis}^{d} tiles have {p} points")
    order = np.argsort(tile, kind="stable")
    centres = np.full((per_axis**d, d), np.nan)
    cov = np.full((per_axis**d, p, p), np.nan)
    for t, idx in enumerate(np.split(order, np.cumsum(counts)[:-1])):
        if len(idx) < p:
            continue
        centres[t] = S[idx].mean(axis=0)
        cov[t] = LedoitWolf(assume_centered=True).fit(Y[idx]).covariance_
    return centres.reshape(shape + (d,)), cov.reshape(shape + (p, p))


def grid_variograms(series, max_lag):
    """Correlation by lag of each entry over a grid of tiles.

    ``rho(h) = 1 - gamma(h) / var``, with ``gamma(h)`` the semivariogram over
    tiles ``h`` apart along an axis (averaged over axes; Cressie 1993,
    Section 2.4) and ``var`` the variance across tiles, both over pairs of
    non-NaN tiles. ``series`` has shape ``(G,) * d + (E,)``; returns
    ``(max_lag, E)``.
    """
    d = series.ndim - 1
    tiles = tuple(range(d))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        var = sum(
            np.nanmean((series - np.nanmean(series, axis=a, keepdims=True)) ** 2, axis=tiles)
            for a in range(d)
        ) / d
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
    """Mean distance between tile centres ``h`` apart along an axis."""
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
    kernel="matern52",
    *,
    target_tiles=60,
    tile_points=4,
    tile_warn=15,
    top_frac=0.05,
    rho_floor=0.0,
    n_grid=400,
    return_details=False,
):
    """Data-based length-scale for the GP prior on ``Xi`` (after Fox and
    Dunson 2015, Appendix C), in covariance space.

    1. Cut the slide into a grid of ``per_axis ** d`` tiles at the quantiles
       of each coordinate, ``per_axis = min(target_tiles, (n / (tile_points p))
       ** (1 / d))``, so that tiles hold about ``tile_points * p`` spots, and
       estimate a Ledoit-Wolf covariance matrix in each.
    2. For each off-diagonal entry, the correlation by lag across tiles,
       ``rho(h) = 1 - gamma(h) / var`` (:func:`grid_variograms`).
    3. Average ``rho`` over the ``top_frac`` share of entries (at least 10)
       that are most correlated over the first three lags, and keep the lags up
       to the first at which that average falls to ``rho_floor`` (at least 3).
    4. Choose ``ell`` minimising ``sum_h (lam k_ell(d_h)^2 - rho(h))^2`` over a
       log grid from a quarter of the first lag distance to twice the span of
       ``S``, with ``lam`` in ``[1e-3, 1]`` profiled out. The kernel enters
       squared because each entry of ``Sigma(s) = Theta Xi(s) Xi(s)^T
       Theta^T`` is quadratic in the GP fields (for Gaussian fields its
       correlation at lag ``h`` is ``k_ell(h)^2``); ``lam < 1`` absorbs the
       estimation noise in the tile covariances.

    Parameters
    ----------
    Y : array_like, shape (n, p)
        The data passed to :func:`scr.model.cavi`.
    S : array_like, shape (n, d), d >= 2
        Coordinates.
    kernel : str
        ``"se"``, ``"matern32"`` or ``"matern52"``.

    Returns
    -------
    float, or (float, dict) with ``return_details=True`` (lag distances,
    ``rho`` averaged over the selected entries, fitted curve, ``lam``,
    tiles per axis, lags used).
    """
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
    return ell, dict(lags=d_use, rho=rho_use, fitted=lam[best] * correlation_at(d_use, ell, kernel) ** 2,
                     lam=float(lam[best]), tiles_per_axis=per_axis, n_lags=int(cut),
                     rho_all_lags=rho_bar, lags_all=d_h)
