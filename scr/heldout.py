"""Identify SCGs with a split likelihood ratio test and e-BH."""

import copy

import numpy as np
import pandas as pd
import torch

from .hsgp import HSGPBasis, clipped_lengthscale
from .model import cavi, scr_init

__all__ = [
    "identify_scgs",
    "ebh_qvalues",
    "correlation_surfaces",
    "variance_slope",
]

CHUNK = 1000  # spots per batch


def ebh_qvalues(log_e):
    """e-BH q-values from log e-values."""
    log_e = np.asarray(log_e, dtype=float)
    m = log_e.size
    order = np.argsort(-log_e, kind="stable")
    log_q = np.minimum(np.log(m / np.arange(1, m + 1)) - log_e[order], 0.0)
    q = np.empty(m)
    q[order] = np.exp(np.minimum.accumulate(log_q[::-1])[::-1])
    return q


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


def _sd(params, mu_Xi, var_Xi):
    """SDs (n, p) of the posterior mean of Sigma(s_i)."""
    none = torch.zeros(2, 0, dtype=torch.long, device=mu_Xi.device)
    return _mean_sd_corr(params, mu_Xi, var_Xi, none)[0]


def _fitted_sd(params):
    """SDs (n, p) at the fitted spots."""
    n = len(params["mu_Xi"])
    return torch.cat(
        [
            _sd(params, params["mu_Xi"][i : i + CHUNK], params["var_Xi"][i : i + CHUNK])
            for i in range(0, n, CHUNK)
        ]
    )


def _predicted_sd(params, store, Phi):
    """SDs (n, p) at the rows of Phi."""
    L, K = params["mu_Theta"].shape[1], params["mu_eta"].shape[1]
    return torch.cat(
        [
            _sd(params, *_predict_xi(store, Phi[i : i + CHUNK], L, K))
            for i in range(0, len(Phi), CHUNK)
        ]
    )


def variance_slope(Y, sd):
    """Slope of log Y^2 on log sd^2 with one intercept per gene. Y, sd: (n, p)."""
    ly = torch.log((Y**2).clamp_min(torch.finfo(Y.dtype).tiny))
    x = 2.0 * torch.log(sd)
    xc, lc = x - x.mean(0), ly - ly.mean(0)
    return (xc * lc).sum() / (xc * xc).sum()


def _fit(Y, rows, basis, init_kwargs, cavi_kwargs):
    """Fit the spots in rows. Returns the fit and its xi_store."""
    half = copy.copy(basis)
    half.Phi = basis.Phi[rows]
    init = scr_init(
        Y[rows].cpu().numpy(), device=Y.device, dtype=Y.dtype, **init_kwargs
    )
    store = {}
    return cavi(Y[rows], init, half, xi_store=store, **(cavi_kwargs or {})), store


def _log_ratio(Y, Phi, params, store, iu, c, gamma):
    """Held-out log likelihood ratio of every pair, (E,).

    Y, Phi: the held-out spots. params, store: the fit to the training spots. The
    predicted SDs are recalibrated as sqrt(c) sd^gamma.
    """
    n, p = Y.shape
    L, K = params["mu_Theta"].shape[1], params["mu_eta"].shape[1]
    ll_vary = torch.zeros(iu.shape[1], device=Y.device, dtype=Y.dtype)
    S = torch.zeros(p, p, device=Y.device, dtype=Y.dtype)
    for i in range(0, n, CHUNK):
        sd, rho = _mean_sd_corr(
            params, *_predict_xi(store, Phi[i : i + CHUNK], L, K), iu
        )
        Z = Y[i : i + CHUNK] / (torch.sqrt(c) * sd**gamma)
        S += Z.T @ Z / n
        a, b, w = Z[:, iu[0]], Z[:, iu[1]], 1.0 - rho**2
        ll_vary += (
            -0.5 * torch.log(w) - (a * a + b * b - 2 * rho * a * b) / (2 * w)
        ).sum(0)
    v = torch.diagonal(S)
    ll_const = -0.5 * n * torch.log(v[iu[0]] * v[iu[1]] - S[iu[0], iu[1]] ** 2) - n
    return ll_vary - ll_const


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
    seed=0,
    record=None,
):
    """Test every gene pair for a spatially varying correlation.

    Y: (n, p) tensor. S: (n, 2) coordinates.
    init_kwargs: arguments of scr_init other than Y.
    ell: lengthscale; None estimates it from each training half.
    basis_kwargs, cavi_kwargs: passed to HSGPBasis and cavi.
    alpha: FDR level. seed: for the random splits.
    record: a list that receives the details of each half.

    Returns a data frame with one row per pair: log_e, p_value, q_value and scg.
    """
    n, p = Y.shape
    S = np.asarray(S, dtype=float)
    iu = torch.triu_indices(p, p, 1, device=Y.device)
    perm = torch.as_tensor(np.random.default_rng(seed).permutation(n), device=Y.device)
    folds = perm[: n // 2], perm[n // 2 :]
    log_r, halves = [], []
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
            halves.append(
                dict(ell=ell_half, c=basis.c_d.tolist(), m=basis.m_d.tolist())
            )
            fit, store = _fit(Y, train, basis, init_kwargs, cavi_kwargs)
            inner = np.random.default_rng([seed, len(halves)]).permutation(len(train))
            inner = torch.as_tensor(inner, device=Y.device)
            a, b = train[inner[: len(train) // 2]], train[inner[len(train) // 2 :]]
            fit_a, store_a = _fit(Y, a, basis, init_kwargs, cavi_kwargs)
            gamma = variance_slope(
                Y[b], _predicted_sd(fit_a["params"], store_a, basis.Phi[b])
            )
            c = (Y[train] ** 2 / _fitted_sd(fit["params"]) ** (2.0 * gamma)).mean(0)
            halves[-1].update(gamma=float(gamma), dispersion_mean=float(c.mean()))
            log_r.append(
                _log_ratio(Y[test], basis.Phi[test], fit["params"], store, iu, c, gamma)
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
                        inner_a=a,
                        inner_b=b,
                        inner_fit=fit_a,
                        inner_store=store_a,
                        dispersion=c,
                        gamma=gamma,
                        log_u=log_r[-1],
                    )
                )
        log_e = (torch.logaddexp(*log_r) - np.log(2.0)).cpu().numpy()

        g, h = iu[0].cpu().numpy(), iu[1].cpu().numpy()
        q = ebh_qvalues(log_e)
        out = pd.DataFrame(
            {
                "edge": [f"{a}-{b}" for a, b in zip(g, h)],
                "gene1": g,
                "gene2": h,
                "log_e": log_e,
                "p_value": np.exp(np.minimum(-log_e, 0.0)),
                "q_value": q,
                "scg": q <= alpha,
            }
        )
    out.attrs["halves"] = halves
    return out
