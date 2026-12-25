"""Identify SCGs by whether a fit to half of the spots predicts the other half."""

import copy

import numpy as np
import pandas as pd
import torch

from .hsgp import HSGPBasis, clipped_lengthscale
from .model import cavi, scr_init

__all__ = [
    "identify_scgs",
    "split_statistic",
    "bh_qvalues",
    "correlation_surfaces",
]

CHUNK = 1000  # spots, or pairs, per batch


def bh_qvalues(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p, kind="stable")
    q = np.empty(m)
    q[order] = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


def split_statistic(Y, sd, rho):
    """T of every pair, (E,): do the held-out products follow the predicted correlations?

    z = Y / sd, scaled to mean square 1
    u = z_j z_k - r (z_j^2 + z_k^2) / 2,  r = mean(z_j z_k)
    T = sqrt(n) mean(L) / sd(L),  L = (u - mean(u)) (rho - mean(rho))

    Y: (n, p) held-out expression. sd (n, p), rho (n, E): predicted at the same spots,
    with the pairs in the order of np.triu_indices(p, 1). If the correlation is constant,
    T is approximately N(0, 1).
    """
    n, p = Y.shape
    j, k = torch.triu_indices(p, p, 1, device=Y.device)
    z = Y / sd
    z = z / torch.sqrt((z**2).mean(0))
    T = []
    for a in range(0, len(j), CHUNK):
        zj, zk = z[:, j[a : a + CHUNK]], z[:, k[a : a + CHUNK]]
        predicted = rho[:, a : a + CHUNK]
        u = zj * zk
        u = u - u.mean(0) * (zj**2 + zk**2) / 2
        L = (u - u.mean(0)) * (predicted - predicted.mean(0))
        spread = L.std(0, correction=0)
        T.append(n**0.5 * L.mean(0) / torch.where(spread > 0, spread, torch.inf))
    return torch.cat(T)


def _mean_sd_corr(params, mu_Xi, var_Xi, iu):
    """SDs (n, p) and correlations (n, E) of the posterior mean of Sigma(s_i)."""
    mu_T = params["mu_Theta"]
    Sig_T = torch.stack(list(params["Sigma_Theta_list"]))
    A = mu_Xi @ mu_Xi.transpose(1, 2)
    A.diagonal(dim1=1, dim2=2).add_(var_Xi.sum(2))
    C = mu_T @ A @ mu_T.T
    sigma2 = params["b_sigma"] / (params["a_sigma"] - 1.0)
    C.diagonal(dim1=1, dim2=2).add_(torch.einsum("ilm,gml->ig", A, Sig_T) + sigma2)
    sd = torch.sqrt(torch.diagonal(C, dim1=1, dim2=2))
    return sd, C[:, iu[0], iu[1]] / (sd[:, iu[0]] * sd[:, iu[1]])


def _predict_xi(store, Phi, L, K):
    """Posterior mean and variance of Xi at the rows of Phi, (n, L, K)."""
    mu = torch.empty(Phi.shape[0], L, K, device=Phi.device, dtype=Phi.dtype)
    var = torch.empty_like(mu)
    for (r, k), (mean_beta, Lc) in store.items():
        mu[:, r, k] = Phi @ mean_beta
        var[:, r, k] = (torch.linalg.solve_triangular(Lc, Phi.T, upper=False) ** 2).sum(
            0
        )
    return mu, var


def correlation_surfaces(params, Phi=None, store=None):
    """SDs (n, p) and correlations (n, E) of the posterior mean of Sigma(s).

    Pairs follow np.triu_indices(p, 1). By default at the fitted spots; for other spots
    give their basis rows Phi and the xi_store of the fit.
    """
    p, L = params["mu_Theta"].shape
    K = params["mu_eta"].shape[1]
    iu = torch.triu_indices(p, p, 1, device=params["mu_Theta"].device)
    n = len(params["mu_Xi"]) if Phi is None else len(Phi)
    parts = []
    for i in range(0, n, CHUNK):
        xi = (
            (params["mu_Xi"][i : i + CHUNK], params["var_Xi"][i : i + CHUNK])
            if Phi is None
            else _predict_xi(store, Phi[i : i + CHUNK], L, K)
        )
        parts.append([x.cpu() for x in _mean_sd_corr(params, *xi, iu)])
    sd, rho = zip(*parts)
    return torch.cat(sd), torch.cat(rho)


def _fit(Y, rows, basis, init_kwargs, cavi_kwargs):
    """Fit the spots in rows. Returns the fit and its xi_store."""
    half = copy.copy(basis)
    half.Phi = basis.Phi[rows]
    init = scr_init(
        Y[rows].cpu().numpy(), device=Y.device, dtype=Y.dtype, **init_kwargs
    )
    store = {}
    return cavi(Y[rows], init, half, xi_store=store, **(cavi_kwargs or {})), store


def identify_scgs(
    Y,
    S,
    init_kwargs,
    *,
    ell=None,
    kernel="matern32",
    basis_kwargs=None,
    cavi_kwargs=None,
    alpha=0.1,
    min_effect=0.05,
    seed=0,
    record=None,
):
    """Test every gene pair for a spatially varying correlation.

    The model is fitted to each random half of the spots and tested on the other half by
    split_statistic. T is the mean of the two statistics and p = 1 - Phi(T). A pair is an
    SCG if its Benjamini-Hochberg q-value is at most alpha and its effect T / sqrt(n / 2)
    is at least min_effect.

    Y: (n, p) tensor. S: (n, 2) coordinates.
    init_kwargs: arguments of scr_init other than Y.
    ell: lengthscale; None estimates it from each training half.
    basis_kwargs, cavi_kwargs: passed to HSGPBasis and cavi.
    alpha: FDR level. min_effect: smallest effect of an SCG, 0 for none.
    seed: for the random halves.
    record: a list that receives the details of each half.

    Returns a data frame with one row per pair: T, effect, p_value, q_value and scg.
    """
    n, p = Y.shape
    S = np.asarray(S, dtype=float)
    perm = torch.as_tensor(np.random.default_rng(seed).permutation(n), device=Y.device)
    folds = perm[: n // 2], perm[n // 2 :]
    T, halves = [], []
    with torch.no_grad():
        for test, train in (folds, folds[::-1]):
            S_train = S[train.cpu().numpy()]
            ell_half, ell_acf, _, acf = (
                clipped_lengthscale(Y[train], S_train, kernel)
                if ell is None
                else (float(ell), None, None, None)
            )
            basis = HSGPBasis(
                S,
                ell_half,
                kernel=kernel,
                device=Y.device,
                dtype=Y.dtype,
                **(basis_kwargs or {}),
            )
            fit, store = _fit(Y, train, basis, init_kwargs, cavi_kwargs)
            sd, rho = correlation_surfaces(fit["params"], basis.Phi[test], store)
            T.append(split_statistic(Y[test].cpu(), sd, rho))
            halves.append(
                dict(ell=ell_half, c=basis.c_d.tolist(), m=basis.m_d.tolist())
            )
            if record is not None:
                record.append(
                    dict(
                        test=test,
                        train=train,
                        basis=basis,
                        fit=fit,
                        xi_store=store,
                        ell_acf=ell_acf,
                        acf=acf,
                        T=T[-1],
                    )
                )
    mean = (T[0] + T[1]) / 2
    p_value = (torch.special.erfc(mean / 2**0.5) / 2).numpy()
    q_value = bh_qvalues(p_value)
    effect = mean.numpy() / np.sqrt(n / 2)
    g, h = np.triu_indices(p, 1)
    out = pd.DataFrame(
        {
            "edge": [f"{a}-{b}" for a, b in zip(g, h)],
            "gene1": g,
            "gene2": h,
            "T": mean.numpy(),
            "effect": effect,
            "p_value": p_value,
            "q_value": q_value,
            "scg": (q_value <= alpha) & (effect >= min_effect),
        }
    )
    out.attrs["halves"] = halves
    return out
