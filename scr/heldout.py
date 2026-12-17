"""SCG identification by held-out likelihood ratios.

The spots are split at random into two interleaved folds. For each fold, SCR is
fitted to the other fold and the correlation field of every gene pair is
predicted at the held-out spots through the HSGP basis. An edge is supported if
its predicted field explains the held-out spots better than any constant
correlation (split likelihood ratio; Wasserman et al. 2020). The resulting
e-values are thresholded with the e-BH procedure (Wang & Ramdas 2022).
"""

import copy

import numpy as np
import pandas as pd
import torch

from .model import cavi, scr_init

__all__ = ["identify_scgs", "ebh_qvalues"]


def ebh_qvalues(log_e):
    """e-BH q-values from log e-values: ``min_{k >= j} min(1, m / (k E_(k)))``."""
    log_e = np.asarray(log_e, dtype=float)
    m = log_e.size
    order = np.argsort(-log_e, kind="stable")
    log_q = np.minimum(np.log(m / np.arange(1, m + 1)) - log_e[order], 0.0)
    q = np.empty(m)
    q[order] = np.exp(np.minimum.accumulate(log_q[::-1])[::-1])
    return q


def _mean_sd_corr(params, mu_Xi, var_Xi, iu):
    """Marginal SDs (n, p) and pairwise correlations (n, E) of E_q[Sigma(s_i)]."""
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
    """Posterior means and variances of Xi at the rows of ``Phi``."""
    mu = torch.empty(Phi.shape[0], L, K, device=Phi.device, dtype=Phi.dtype)
    var = torch.empty_like(mu)
    for (r, k), (mean_beta, Lc) in store.items():
        mu[:, r, k] = Phi @ mean_beta
        var[:, r, k] = (torch.linalg.solve_triangular(Lc, Phi.T, upper=False) ** 2).sum(0)
    return mu, var


def _log_ratio(Y, Phi, params, store, iu, chunk):
    """log L(predicted field) - max log L(constant covariance), per edge."""
    n, p = Y.shape
    L, K = params["mu_Theta"].shape[1], params["mu_eta"].shape[1]
    ll_vary = torch.zeros(iu.shape[1], device=Y.device, dtype=Y.dtype)
    S = torch.zeros(p, p, device=Y.device, dtype=Y.dtype)
    for i in range(0, n, chunk):
        sd, rho = _mean_sd_corr(params, *_predict_xi(store, Phi[i : i + chunk], L, K), iu)
        Z = Y[i : i + chunk] / sd
        S += Z.T @ Z / n
        a, b, w = Z[:, iu[0]], Z[:, iu[1]], 1.0 - rho**2
        ll_vary += (-0.5 * torch.log(w) - (a * a + b * b - 2 * rho * a * b) / (2 * w)).sum(0)
    v = torch.diagonal(S)
    ll_const = -0.5 * n * torch.log(v[iu[0]] * v[iu[1]] - S[iu[0], iu[1]] ** 2) - n
    return ll_vary - ll_const


def identify_scgs(Y, basis, init_kwargs, *, params=None, cavi_kwargs=None, alpha=0.1,
                  seed=0, gene_names=None, chunk=1000):
    """Identify spatially co-expressed gene pairs by held-out likelihood ratios.

    For edge (g, h), ``E`` is the likelihood of the held-out spots under the
    correlation field predicted from the other fold, divided by their maximised
    likelihood under a constant correlation (with free variances), averaged
    over the two folds. If the correlation is constant, ``E`` has mean at most 1
    (treating the shape of the fitted variance fields as known).

    Parameters
    ----------
    Y : torch.Tensor, shape (n, p)
        Observations, on the device/dtype of ``basis``.
    basis : scr.HSGPBasis
        Basis at all ``n`` spots, e.g. ``select_lengthscale(...)["basis"]``.
    init_kwargs : dict
        Arguments of :func:`scr.scr_init` other than ``Y`` (``L``, ``K``, ...).
    params : dict, optional
        ``params`` of the full-data fit; adds ``spatial_sd``, the spatial SD of
        the fitted correlation (an effect size, not used in the decision).
    cavi_kwargs : dict, optional
        Passed to :func:`scr.cavi` (``max_iter``, ``tol``, ...).
    alpha : float, optional
        FDR level. Defaults to ``0.1``.
    seed : int, optional
        Seed of the random split. Defaults to ``0``.
    gene_names : sequence, optional
        Labels of the ``p`` genes. Defaults to ``0, ..., p-1``.
    chunk : int, optional
        Number of spots processed at once. Defaults to ``1000``.

    Returns
    -------
    pandas.DataFrame
        One row per edge: ``edge``, ``gene1``, ``gene2``, ``log_e``,
        ``p_value`` (``min(1, 1/E)``), ``q_value`` (e-BH), ``scg``
        (``q_value <= alpha``) and, with ``params``, ``spatial_sd``.
    """
    n, p = Y.shape
    iu = torch.triu_indices(p, p, 1, device=Y.device)
    perm = torch.as_tensor(np.random.default_rng(seed).permutation(n), device=Y.device)
    folds = perm[: n // 2], perm[n // 2 :]
    log_r = []
    with torch.no_grad():
        for test, train in (folds, folds[::-1]):
            half = copy.copy(basis)
            half.Phi = basis.Phi[train]
            init = scr_init(Y[train].cpu().numpy(), device=Y.device, dtype=Y.dtype, **init_kwargs)
            store = {}
            fit = cavi(Y[train], None, init, basis=half, xi_store=store,
                       **{"verbose": False, **(cavi_kwargs or {})})
            log_r.append(_log_ratio(Y[test], basis.Phi[test], fit["params"], store, iu, chunk))
        log_e = (torch.logaddexp(*log_r) - np.log(2.0)).cpu().numpy()

        names = np.arange(p) if gene_names is None else np.asarray(gene_names)
        g, h = names[iu[0].cpu().numpy()], names[iu[1].cpu().numpy()]
        q = ebh_qvalues(log_e)
        out = pd.DataFrame({
            "edge": [f"{a}-{b}" for a, b in zip(g, h)], "gene1": g, "gene2": h,
            "log_e": log_e, "p_value": np.exp(np.minimum(-log_e, 0.0)),
            "q_value": q, "scg": q <= alpha,
        })
        if params is not None:
            rho = torch.cat([
                _mean_sd_corr(params, params["mu_Xi"][i : i + chunk], params["var_Xi"][i : i + chunk], iu)[1]
                for i in range(0, n, chunk)])
            out["spatial_sd"] = rho.std(0).cpu().numpy()
    return out
