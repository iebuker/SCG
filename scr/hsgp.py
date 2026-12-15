"""Hilbert-space GP (HSGP) approximation for the spatial fields Xi.

Each slice ``Xi[:, r, k]`` is represented as

    Xi[:, r, k] = Phi @ beta_rk,     beta_rk ~ N(0, diag(prior_var)),

where ``Phi`` (n x m) holds the Laplacian eigenfunctions of a box
``[-L_1, L_1] x [-L_2, L_2]`` around the centred spots (a 2D tensor-product
sine basis with Dirichlet boundary conditions; Solin & Sarkka 2020;
Riutort-Mayol et al. 2023) and ``prior_var`` holds the kernel's spectral
density at the square-root eigenvalues. This approximates the zero-mean GP
prior ``N(0, K)`` of the exact model; nothing else in the model changes.
Supported kernels: squared exponential, Matern 3/2 and Matern 5/2
(:mod:`scr.kernels`).

The boundary factor and the number of basis functions per dimension follow
from the kernel and length-scale by the rules of Riutort-Mayol et al. (2023,
Section 4.3.1), with a margin at the data edges (:func:`scr.kernels.hsgp_rules`).
:func:`select_lengthscale` estimates the length-scale from the data by a
covariance-space acf rule (:func:`scr.kernels.acf_lengthscale`), fits, and
checks the basis as in the paper's Phase B.

The variational factor for each slice is a full m x m Gaussian over
``beta_rk``. The rest of CAVI only needs the per-spot marginal means and
variances of Xi, so :func:`update_xi_hsgp` returns ``mu_Xi`` and ``var_Xi``
in the same format as :func:`scr.model.update_xi` and can be dropped into the
same loop. The per-slice coefficient means and Cholesky factors are optionally
stored, which gives exact joint draws of the fields.
"""

import copy
import math
import time

import numpy as np
import torch

from .kernels import (
    half_range,
    hsgp_rules,
    smallest_lengthscale,
    acf_lengthscale,
    lengthscale_diagnostic,
    min_valid_lengthscale,
    spectral_density_2d,
)
from .model import cavi, xi_moment_terms
from .utils import DEVICE, DTYPE

__all__ = [
    "HSGPBasis",
    "update_xi_hsgp",
    "select_lengthscale",
]


class HSGPBasis:
    """Tensor-product sine basis on a box around the spots.

    Parameters
    ----------
    S : array_like, shape (n, 2)
        Spot coordinates.
    ell : float
        Kernel length-scale, in the units of ``S``.
    kernel : {"matern52", "matern32", "se"}, optional
        Covariance function. Defaults to ``"matern52"``.
    m : int, sequence of 2 ints, or None, optional
        Number of basis functions per dimension. ``None`` (default) uses the
        minimum valid value of Riutort-Mayol et al. (2023) for ``ell``, ``c``
        and the kernel, plus ``extra_m``.
    c : float, sequence of 2 floats, or None, optional
        Boundary factor per dimension (box half-width ``L_d = c_d S_d``, with
        ``S_d`` the half-range of the coordinates). ``None`` (default) uses the
        value of :func:`scr.kernels.hsgp_rules`: the paper's minimum
        ``max(k_c ell / S_d, 1.2)``, raised if needed to leave ``edge_margin``
        length-scales between the data and the boundary.
    edge_margin : float or None, optional
        Margin, in length-scales, between the data and the box boundary when
        ``c`` is chosen by the rules. ``None`` gives the paper's minimum ``c``.
        Defaults to ``2.0``.
    sigma2 : float, optional
        Marginal variance of the GP. Defaults to ``1.0``.
    extra_m : int, optional
        Added to each rule-based ``m_d`` (Phase B of the paper adds 5).
        Ignored when ``m`` is given. Defaults to ``0``.
    prune_tol : float or None, optional
        If given, drop basis functions whose prior variance is below
        ``prune_tol * max(prior_var)``. Defaults to ``None``: the full tensor
        product of ``m_1 * m_2`` functions, as in the paper.

    Attributes
    ----------
    Phi, prior_var : torch.Tensor
        Basis matrix (n x m) and prior variances (m,).
    m_d, c_d, S_half, Lbox, center : numpy.ndarray
        Per-dimension settings.
    ell_min : numpy.ndarray
        Smallest length-scale these settings represent accurately, per
        dimension (Section 4.5 of the paper).
    valid : bool
        Whether ``ell`` passes the paper's length-scale diagnostic.
    """

    def __init__(
        self,
        S,
        ell,
        *,
        kernel="matern52",
        m=None,
        c=None,
        edge_margin=2.0,
        sigma2=1.0,
        extra_m=0,
        prune_tol=None,
        device=None,
        dtype=None,
    ):
        device = DEVICE if device is None else device
        dtype = DTYPE if dtype is None else dtype
        S = np.asarray(S, dtype=float)
        center, S_half = half_range(S)
        c_rule, m_rule = hsgp_rules(S_half, ell, kernel, edge_margin)
        c_d = c_rule if c is None else np.broadcast_to(np.asarray(c, dtype=float), S_half.shape).copy()
        if m is None:
            m_d = (np.ceil(min_valid_lengthscale(S_half, c_d, 1, kernel) / ell - 1e-9).astype(int)
                   if c is not None else m_rule) + int(extra_m)
        else:
            m_d = np.broadcast_to(np.asarray(m, dtype=int), S_half.shape).copy()
        Lbox = c_d * S_half
        X = S - center

        J1, J2 = np.meshgrid(np.arange(1, m_d[0] + 1), np.arange(1, m_d[1] + 1), indexing="ij")
        J1, J2 = J1.ravel(), J2.ravel()
        w1 = math.pi * J1 / (2.0 * Lbox[0])
        w2 = math.pi * J2 / (2.0 * Lbox[1])
        prior = spectral_density_2d(np.sqrt(w1**2 + w2**2), ell, kernel, sigma2)
        if prune_tol is not None:
            keep = prior >= prune_tol * prior.max()
            J1, J2, w1, w2, prior = J1[keep], J2[keep], w1[keep], w2[keep], prior[keep]

        phi1 = np.sin(w1[None, :] * (X[:, [0]] + Lbox[0])) / math.sqrt(Lbox[0])
        phi2 = np.sin(w2[None, :] * (X[:, [1]] + Lbox[1])) / math.sqrt(Lbox[1])

        self.Phi = torch.as_tensor(phi1 * phi2, device=device, dtype=dtype)
        self.prior_var = torch.as_tensor(prior, device=device, dtype=dtype)
        self.m = self.Phi.shape[1]
        self.ell, self.kernel, self.sigma2, self.edge_margin = ell, kernel, sigma2, edge_margin
        self.m_d, self.c_d, self.S_half, self.Lbox, self.center = m_d, c_d, S_half, Lbox, center
        self.ell_min = min_valid_lengthscale(S_half, c_d, m_d, kernel)
        self.valid = lengthscale_diagnostic(ell, S_half, c_d, m_d, kernel)

    def kernel_matrix(self):
        """Implied (approximate) kernel matrix Phi diag(prior_var) Phi^T."""
        return (self.Phi * self.prior_var) @ self.Phi.T


def update_xi_hsgp(
    Y,
    basis,
    mu_Theta,
    Sigma_Theta_list,
    mu_eta,
    Sigma_eta_list,
    mu_Xi,
    var_Xi,
    a_sigma,
    b_sigma,
    store=None,
):
    """HSGP version of :func:`scr.model.update_xi` (exact CAVI slice updates).

    For slice (r, k) the expected log joint is
        -1/2 sum_i alpha_i Xi_irk^2 + sum_i b_i Xi_irk + log prior,
    with M = sum_g E[1/sigma_g^2] E[theta_g theta_g^T] (L x L) and
    Me_i = E[eta_i eta_i^T] (K x K):
        alpha_i = M[r, r] Me_i[k, k],
        b_i = mu_eta[i, k] (sum_g E[1/sigma_g^2] y_ig mu_theta_gr)
              - sum_{(r',k') != (r,k)} M[r, r'] mu_Xi[i, r', k'] Me_i[k, k'].
    These are computed by :func:`scr.model.xi_moment_terms`, shared with the
    exact-GP update. With the prior ``Xi[:, r, k] = Phi beta``:

        P = diag(1 / prior_var) + Phi^T diag(alpha) Phi      (m x m)
        E[beta] = P^{-1} Phi^T b,    Cov[beta] = P^{-1}
        mu_Xi[:, r, k] = Phi E[beta]
        var_Xi[:, r, k] = rowsum( (L^{-1} Phi^T)^T ** 2 ),  P = L L^T

    Cost per slice is O(n m^2 + m^3) instead of O(n^3).

    If ``store`` is a dict, ``store[(r, k)] = (E[beta], L)`` is saved so that
    joint draws of a field are ``Phi @ (E[beta] + L^{-T} z)``, z ~ N(0, I).
    """
    _, L = mu_Theta.shape
    K = mu_eta.shape[1]
    Phi = basis.Phi
    prior_prec = 1.0 / basis.prior_var
    M, Me, Yw, C = xi_moment_terms(
        Y, mu_Theta, Sigma_Theta_list, mu_eta, Sigma_eta_list, mu_Xi, a_sigma, b_sigma
    )
    for k in range(K):
        for r in range(L):
            alpha = torch.clamp(M[r, r] * Me[:, k, k], min=1e-12)
            own = M[r, r] * Me[:, k, k] * mu_Xi[:, r, k]
            bvec = mu_eta[:, k] * Yw[:, r] - (C[:, r, k] - own)

            P = (Phi * alpha[:, None]).T @ Phi
            P.diagonal().add_(prior_prec)
            P = 0.5 * (P + P.T)
            Lc = torch.linalg.cholesky(P)
            mean_beta = torch.cholesky_solve((Phi.T @ bvec)[:, None], Lc).squeeze(1)
            mvec = Phi @ mean_beta
            V = torch.linalg.solve_triangular(Lc, Phi.T, upper=False)  # (m, n)
            vdiag = (V * V).sum(0)

            delta = mvec - mu_Xi[:, r, k]
            C += M[:, r][None, :, None] * (delta[:, None] * Me[:, k, :])[:, None, :]
            mu_Xi[:, r, k] = mvec
            var_Xi[:, r, k] = vdiag
            if store is not None:
                store[(r, k)] = (mean_beta, Lc)

    return mu_Xi, var_Xi


def _clone_init(init):
    return {
        k: (v.clone() if torch.is_tensor(v)
            else [t.clone() for t in v] if isinstance(v, list) and v and torch.is_tensor(v[0])
            else copy.deepcopy(v))
        for k, v in init.items()
    }


def _fitted_fisher_z(params, idx):
    """atanh of the posterior-mean correlation at spots ``idx``, all pairs."""
    mu_T = params["mu_Theta"]
    Sig_T = torch.stack(params["Sigma_Theta_list"])
    mu_X, v_X = params["mu_Xi"][idx], params["var_Xi"][idx]
    p, L = mu_T.shape
    A = torch.einsum("ilk,imk->ilm", mu_X, mu_X)
    A.diagonal(dim1=1, dim2=2).add_(v_X.sum(2))
    C = torch.einsum("gl,ilm,hm->igh", mu_T, A, mu_T)
    var_e = params["b_sigma"] / (params["a_sigma"] - 1.0)
    C.diagonal(dim1=1, dim2=2).add_(torch.einsum("ilm,gml->ig", A, Sig_T) + var_e)
    d = torch.sqrt(torch.diagonal(C, dim1=1, dim2=2))
    R = C / d[:, :, None] / d[:, None, :]
    iu = torch.triu_indices(p, p, 1)
    return torch.atanh(torch.clamp(R[:, iu[0], iu[1]], -0.999, 0.999))


def select_lengthscale(
    Y,
    S,
    init,
    *,
    kernel="matern52",
    max_m=30,
    edge_margin=2.0,
    cavi_kwargs=None,
    extra_m=5,
    sigma2=1.0,
    stable_tol=0.01,
    n_check=500,
    acf_kwargs=None,
    verbose=True,
):
    """Pick the HSGP length-scale from the data, build the basis by the rules,
    fit, and check the number of basis functions.

    1. ``ell`` is the data-based estimate of :func:`scr.kernels.acf_lengthscale`
       (the squared kernel fitted to the correlation by lag of tile-wise
       covariance matrices), clipped to ``[ell_lo, ell_hi]``: ``ell_lo`` is the smallest
       length-scale the rules can represent with at most ``max_m`` basis
       functions per dimension, ``ell_hi`` the larger half-range of ``S``.
    2. ``c_d`` and ``m_d`` follow from ``ell`` by the rules of Riutort-Mayol et
       al. (2023, Section 4.3.1) with the edge margin (:func:`scr.kernels.hsgp_rules`).
    3. The model is fitted by :func:`scr.model.cavi` with its stopping rule
       (relative L2 change of the variational parameters); ``cavi_kwargs``
       sets ``max_iter``, ``min_iter`` and ``tol``.
    4. Check (the paper's Phase B): refit with ``extra_m`` more basis functions
       per dimension; the basis is adequate if the Fisher-z correlation
       surfaces change by less than ``stable_tol`` on average (at ``n_check``
       random spots). ``extra_m=0`` skips the check.

    The ELBO is not used to choose ``ell``: in simulations it increased
    monotonically with ``ell`` (mean-field VB favours smoother priors) and
    picked the longest length-scale even when the truth was short.

    Parameters
    ----------
    Y : torch.Tensor, shape (n, p)
        The data passed to :func:`scr.model.cavi`.
    S : array_like, shape (n, 2)
        Coordinates.
    init : dict
        Initialisation from :func:`scr.model.scr_init` (not modified).
    cavi_kwargs : dict, optional
        Passed to :func:`scr.model.cavi` (for example ``max_iter``, ``tol``).
    acf_kwargs : dict, optional
        Passed to :func:`scr.kernels.acf_lengthscale`.

    Returns
    -------
    dict
        ``ell`` (used), ``ell_acf`` (before clipping), ``clipped``,
        ``acf`` (lag distances, correlation by lag, fitted curve, ``lam``),
        ``fit`` (the cavi output), ``basis`` and ``phase_b``.
    """
    S = np.asarray(S, dtype=float)
    _, S_half = half_range(S)
    ell_v, acf = acf_lengthscale(
        Y.detach().cpu().numpy() if torch.is_tensor(Y) else np.asarray(Y),
        S, kernel=kernel, return_details=True, **(acf_kwargs or {}))
    lo = smallest_lengthscale(S_half, kernel, max_m, edge_margin)
    hi = float(S_half.max())
    ell = float(min(max(ell_v, lo), hi))
    if verbose:
        note = "" if ell == ell_v else f" (acf estimate {ell_v:.4g} clipped to [{lo:.4g}, {hi:.4g}])"
        print(f"length-scale {ell:.4g}{note}; {acf['tiles_per_axis']} tiles per axis, "
              f"{acf['n_lags']} lags, lam {acf['lam']:.3f}", flush=True)

    def _fit(basis):
        t0 = time.time()
        kwargs = {"verbose": False, **(cavi_kwargs or {})}
        out = cavi(Y, None, _clone_init(init), basis=basis, **kwargs)
        return out, time.time() - t0

    basis = HSGPBasis(S, ell, kernel=kernel, sigma2=sigma2, edge_margin=edge_margin)
    out, secs = _fit(basis)
    if verbose:
        print(f"fit: c={np.round(basis.c_d, 2)}  m={basis.m_d}  ({basis.m} functions)  "
              f"{len(out['trace']['L2_rel'])} sweeps  [{secs:.0f}s]", flush=True)
    result = dict(ell=ell, ell_acf=ell_v, clipped=bool(ell != ell_v), acf=acf,
                  fit=out, basis=basis, phase_b=None)

    if extra_m > 0:
        basis_b = HSGPBasis(S, ell, kernel=kernel, sigma2=sigma2, extra_m=extra_m,
                            edge_margin=edge_margin)
        out_b, secs = _fit(basis_b)
        n = S.shape[0]
        idx = torch.as_tensor(np.random.default_rng(0).choice(n, min(n, n_check), replace=False))
        dz = (_fitted_fisher_z(out_b["params"], idx) - _fitted_fisher_z(out["params"], idx)).abs().mean()
        result["phase_b"] = dict(m=basis_b.m_d.tolist(), mean_abs_change_fisher_z=float(dz),
                                 stable=bool(dz < stable_tol), seconds=round(secs, 1))
        if verbose:
            print(f"Phase B: m={basis_b.m_d} -> mean |change| in Fisher-z surfaces {float(dz):.4f} "
                  f"({'stable' if dz < stable_tol else 'NOT stable'})", flush=True)
    return result
