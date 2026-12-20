"""Hilbert-space GP approximation of the fields (Solin and Sarkka, 2020):

    Xi[:, r, k] = Phi beta_rk,  beta_rk ~ N(0, diag(s)),

with Phi (n, m) the Laplacian eigenfunctions of a box around the spots and s the
kernel's spectral density at the square roots of their eigenvalues. Sizing of
the box and of m from Riutort-Mayol et al. (2023); see scr.kernels.

q(beta_rk) is a full m x m Gaussian. The other updates need only the mean and
variance of Xi at each spot, which update_xi_hsgp gives slice by slice."""

import copy
import math
import time
import warnings

import numpy as np
import torch

from .kernels import (
    half_range,
    hsgp_rules,
    smallest_lengthscale,
    acf_lengthscale,
    min_valid_lengthscale,
    spectral_density_2d,
)
from .model import cavi, xi_moment_terms
from .utils import DEVICE, DTYPE

__all__ = [
    "HSGPBasis",
    "update_xi_hsgp",
    "select_lengthscale",
    "check_basis",
]

MAX_M = 30  # most functions per axis the estimated lengthscale may need
STABLE_TOL = 0.01  # check_basis: largest mean change on the Fisher z scale
N_CHECK = 500  # check_basis: spots compared


def per_axis(x, dtype, S_half):
    """A number, or one per axis, as one per axis."""
    return np.broadcast_to(np.asarray(x, dtype=dtype), S_half.shape).copy()


class HSGPBasis:
    """The basis at the spots S (n, 2) for lengthscale ell, in the units of S.

    m (functions per axis) and c (box half-width over the half-range of S) take a
    number or one per axis; "auto" gives the minimum of scr.kernels.hsgp_rules, and a
    smaller number gives a warning. The fields have unit prior variance: the scale of
    Sigma(s) is carried by Theta.

    Phi (n, m) and prior_var (m,) are the basis and s; m_d and c_d the sizes used;
    ell_min the smallest lengthscale they represent; valid whether both are at least
    their minimum."""

    def __init__(
        self,
        S,
        ell,
        *,
        kernel="matern32",
        m="auto",
        c="auto",
        device=None,
        dtype=None,
    ):
        device = DEVICE if device is None else device
        dtype = DTYPE if dtype is None else dtype
        S = np.asarray(S, dtype=float)
        center, S_half = half_range(S)
        c_min, _ = hsgp_rules(S_half, ell, kernel)
        c_d = (
            c_min if isinstance(c, str) and c == "auto" else per_axis(c, float, S_half)
        )
        # k_m c_d S_d / ell functions at the box that is used
        m_min = min_valid_lengthscale(S_half, c_d, 1, kernel) / ell
        m_min = np.ceil(m_min - 1e-9).astype(int)
        m_d = m_min if isinstance(m, str) and m == "auto" else per_axis(m, int, S_half)
        valid = bool(np.all(c_d >= c_min - 1e-9) and np.all(m_d >= m_min))
        if not valid:
            warnings.warn(
                f"HSGP basis below its minimum for lengthscale {ell:.3g}: "
                f"c = {np.round(c_d, 2)} (minimum {np.round(c_min, 2)}), "
                f"m = {m_d} (minimum {m_min})"
            )
        Lbox = c_d * S_half
        X = S - center

        J1, J2 = np.meshgrid(
            np.arange(1, m_d[0] + 1), np.arange(1, m_d[1] + 1), indexing="ij"
        )
        J1, J2 = J1.ravel(), J2.ravel()
        w1 = math.pi * J1 / (2.0 * Lbox[0])
        w2 = math.pi * J2 / (2.0 * Lbox[1])
        prior = spectral_density_2d(np.sqrt(w1**2 + w2**2), ell, kernel)

        phi1 = np.sin(w1[None, :] * (X[:, [0]] + Lbox[0])) / math.sqrt(Lbox[0])
        phi2 = np.sin(w2[None, :] * (X[:, [1]] + Lbox[1])) / math.sqrt(Lbox[1])

        self.Phi = torch.as_tensor(phi1 * phi2, device=device, dtype=dtype)
        self.prior_var = torch.as_tensor(prior, device=device, dtype=dtype)
        self.m = self.Phi.shape[1]
        self.ell, self.kernel = ell, kernel
        self.m_d, self.c_d, self.S_half, self.Lbox, self.center = (
            m_d,
            c_d,
            S_half,
            Lbox,
            center,
        )
        self.ell_min = min_valid_lengthscale(S_half, c_d, m_d, kernel)
        self.valid = valid

    def kernel_matrix(self):
        """Phi diag(s) Phi^T, the covariance the basis implies."""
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
    """Slice Xi[:, r, k] = Phi beta, one after another:

        beta ~ N(P^{-1} Phi^T b, P^{-1}),  P = diag(1 / s) + Phi^T diag(alpha) Phi,

    alpha and b from scr.model.xi_moment_terms. O(n m^2 + m^3) per slice. mu_Xi and
    var_Xi are changed in place. store[(r, k)] = (E[beta], L), P = L L^T, gives
    the mean and variance of the field at new rows of Phi."""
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
    """A copy of an initial state, so that a fit does not change it."""
    return {
        k: (
            v.clone()
            if torch.is_tensor(v)
            else [t.clone() for t in v]
            if isinstance(v, list) and v and torch.is_tensor(v[0])
            else copy.deepcopy(v)
        )
        for k, v in init.items()
    }


def _fitted_fisher_z(params, idx):
    """atanh of the fitted correlations at the spots idx, (len(idx), E)."""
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


def _timed_fit(Y, init, basis, cavi_kwargs):
    """The fit from a copy of init, and its seconds."""
    t0 = time.time()
    out = cavi(Y, _clone_init(init), basis, **(cavi_kwargs or {}))
    return out, time.time() - t0


def clipped_lengthscale(Y, S, kernel="matern32"):
    """scr.kernels.acf_lengthscale of Y (n, p) at S (n, 2), clipped to [lo, hi]: lo
    the smallest lengthscale MAX_M functions per axis represent, hi the half-range
    of S. Returns the clipped and the unclipped value, (lo, hi) and the acf fit."""
    _, S_half = half_range(S)
    ell_acf, acf = acf_lengthscale(
        Y.detach().cpu().numpy() if torch.is_tensor(Y) else np.asarray(Y),
        S,
        kernel=kernel,
    )
    lo = smallest_lengthscale(S_half, kernel, MAX_M)
    hi = float(S_half.max())
    return float(min(max(ell_acf, lo), hi)), ell_acf, (lo, hi), acf


def select_lengthscale(Y, S, init, *, kernel="matern32", cavi_kwargs=None):
    """The lengthscale from the data, the basis by the sizing rules, and the fit.

    ell is scr.kernels.acf_lengthscale, clipped to what MAX_M functions per axis can
    represent and to the half-range of S. It is not chosen by the ELBO, which in
    simulations increased with ell even when the true fields were short. cavi_kwargs
    goes to scr.cavi.

    Returns a dict: ell, ell_acf (before clipping), clipped, acf, fit, basis and
    seconds."""
    S = np.asarray(S, dtype=float)
    ell, ell_v, _, acf = clipped_lengthscale(Y, S, kernel)
    basis = HSGPBasis(S, ell, kernel=kernel)
    out, secs = _timed_fit(Y, init, basis, cavi_kwargs)
    return dict(
        ell=ell,
        ell_acf=ell_v,
        clipped=bool(ell != ell_v),
        acf=acf,
        fit=out,
        basis=basis,
        seconds=round(secs, 1),
    )


def check_basis(Y, S, init, selected, extra_m=5, cavi_kwargs=None):
    """Phase B of Riutort-Mayol et al. (2023, Sect. 4.5) for a select_lengthscale
    result: refit with extra_m more functions per axis. The basis is adequate if the
    fitted correlations change by less than STABLE_TOL on the Fisher z scale, on
    average over N_CHECK spots. Returns m, mean_abs_change_fisher_z, stable, seconds."""
    S = np.asarray(S, dtype=float)
    basis = selected["basis"]
    more = HSGPBasis(S, selected["ell"], kernel=basis.kernel, m=basis.m_d + extra_m)
    out, secs = _timed_fit(Y, init, more, cavi_kwargs)
    n = S.shape[0]
    idx = torch.as_tensor(
        np.random.default_rng(0).choice(n, min(n, N_CHECK), replace=False)
    )
    dz = (
        (
            _fitted_fisher_z(out["params"], idx)
            - _fitted_fisher_z(selected["fit"]["params"], idx)
        )
        .abs()
        .mean()
    )
    return dict(
        m=more.m_d.tolist(),
        mean_abs_change_fisher_z=float(dz),
        stable=bool(dz < STABLE_TOL),
        seconds=round(secs, 1),
    )
