"""SCGs by crossfit likelihood ratios. For a pair (g, h), the null is a
correlation rho_gh(s) that does not depend on s.

Split the spots into D0 and D1 and fit SCR to D1. Each gene's dispersion is the
mean squared Pearson residual of that fit over the spots of D1,

    c_g = (1 / |D1|) sum_{i in D1} (y_ig / sdhat_ig)^2,

and with z_ig = y_ig / (sdhat_ig sqrt(c_g)), the pair at spot i of D0 over its
predicted SDs rescaled by the dispersion,

    log U = sum_{i in D0} log N(z_i | 0, R(rhohat_i))
            - max_Psi sum_{i in D0} log N(z_i | 0, Psi),

rhohat_i the predicted correlation, R(rho) the 2 x 2 correlation matrix and Psi
one covariance for all spots. The null lets each gene's variance take any constant
factor through Psi; c_g gives the alternative the same freedom, estimated from D1,
so a predicted SD that is too small by a constant factor does not count against it. E averages U and its value with D0 and D1 swapped
(Wasserman, Ramdas and Balakrishnan, 2020, eq. 10). Under the null E has mean at
most 1 when the predicted SDs are right up to a constant per gene, so
P(E >= 1 / alpha) <= alpha. Pairs are selected by e-BH (Wang and Ramdas, 2022),
which needs no assumption on the dependence between pairs.

The lengthscale, the basis, the starting values, the fit and the dispersions for D0
all come from the expression of D1 alone; only the coordinates of D0 are used before the test."""

import copy

import numpy as np
import pandas as pd
import torch

from .hsgp import HSGPBasis, clipped_lengthscale
from .model import cavi, scr_init

__all__ = ["identify_scgs", "ebh_qvalues", "correlation_surfaces"]

CHUNK = 1000  # spots at a time, to bound memory


def ebh_qvalues(log_e):
    """q_(j) = min_{k >= j} min(1, m / (k E_(k))), E_(1) >= ... >= E_(m): the smallest
    level at which e-BH selects pair j."""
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
    """SDs (n, p) and correlations (n, E) of the posterior mean of Sigma(s), on the
    CPU, pairs in the order of np.triu_indices(p, 1). At the fitted spots, or at the
    rows of Phi (n, M) given the xi_store of the fit."""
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


def _dispersion(Y, params):
    """c (p,): c_g = mean_i (y_ig / sd_ig)^2 over the spots of Y (n, p), the spots the
    fit params was fitted to, sd_ig the SD of the posterior mean of Sigma(s_i)."""
    n, p = Y.shape
    none = torch.zeros(2, 0, dtype=torch.long, device=Y.device)  # no pairs needed
    total = torch.zeros(p, device=Y.device, dtype=Y.dtype)
    for i in range(0, n, CHUNK):
        sd, _ = _mean_sd_corr(
            params,
            params["mu_Xi"][i : i + CHUNK],
            params["var_Xi"][i : i + CHUNK],
            none,
        )
        total += ((Y[i : i + CHUNK] / sd) ** 2).sum(0)
    return total / n


def _log_ratio(Y, Phi, params, store, iu, scale):
    """log U for every pair. Y and Phi are the held-out spots, params and store the
    fit to the others, scale (p,) = sqrt(c) multiplies the predicted SDs. The
    maximizing Psi is the second moment S of z, where the log-likelihood is
    -n log|S| / 2 - n, dropping n log(2 pi) as in the first term."""
    n, p = Y.shape
    L, K = params["mu_Theta"].shape[1], params["mu_eta"].shape[1]
    ll_vary = torch.zeros(iu.shape[1], device=Y.device, dtype=Y.dtype)
    S = torch.zeros(p, p, device=Y.device, dtype=Y.dtype)
    for i in range(0, n, CHUNK):
        sd, rho = _mean_sd_corr(
            params, *_predict_xi(store, Phi[i : i + CHUNK], L, K), iu
        )
        Z = Y[i : i + CHUNK] / (sd * scale)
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
    (
        """SCGs of the tensor Y (n, p), one row per pair: log_e, q_value,
    p_value = min(1, 1 / E) and scg = (q_value <= alpha).

    S: (n, 2). ell=None estimates the lengthscale from each training half
    (scr.hsgp.clipped_lengthscale); a number, fixed in advance, is used for both.
    init_kwargs holds the arguments of scr.scr_init other than Y, basis_kwargs those
    of scr.HSGPBasis (m, c) and cavi_kwargs goes to scr.cavi. seed draws the split.
    attrs["halves"] records ell, c and m of the two fits.

    A list given as record receives a dict per half: the spots in test and train,
    the basis at all spots, the fit, its xi_store, the acf fit, the dispersions c (p,)
    and log_u (E,). Genes are numbered from 0 as the columns of Y; an effect size is
    the SD over spots of scr.correlation_surfaces of the fit to all spots."""
        ""
    )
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
            half = copy.copy(basis)
            half.Phi = basis.Phi[train]
            init = scr_init(
                Y[train].cpu().numpy(), device=Y.device, dtype=Y.dtype, **init_kwargs
            )
            store = {}
            fit = cavi(Y[train], init, half, xi_store=store, **(cavi_kwargs or {}))
            c = _dispersion(Y[train], fit["params"])
            halves[-1]["dispersion_mean"] = float(c.mean())
            log_r.append(
                _log_ratio(
                    Y[test],
                    basis.Phi[test],
                    fit["params"],
                    store,
                    iu,
                    torch.sqrt(c),
                )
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
                        dispersion=c,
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
