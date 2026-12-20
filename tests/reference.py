"""Dense references for the tests: the exact-GP update of Xi that the HSGP update
approximates, and the starting Xi and noise variances spot by spot. Not part of the
package."""

import numpy as np
import torch

from scr.model import xi_moment_terms


def update_xi(
    Y,
    Kmat,
    mu_Theta,
    Sigma_Theta_list,
    mu_eta,
    Sigma_eta_list,
    mu_Xi,
    var_Xi,
    a_sigma,
    b_sigma,
    jitter=1e-8,
):
    """Slice Xi[:, r, k] under the exact GP prior N(0, K), one after another:

        S = (K^{-1} + diag(alpha))^{-1} = K - K W^{-1} K,  W = K + diag(1 / alpha),
        mean S b,  variances diag(K) - colsum((L^{-1} K)^2),  W = L L^T,

    alpha and b from xi_moment_terms. O(n^3) per slice: the reference for
    scr.hsgp.update_xi_hsgp. mu_Xi and var_Xi are changed in place."""
    n, p = Y.shape
    p2, L = mu_Theta.shape
    assert p2 == p
    n2, K = mu_eta.shape
    assert n2 == n
    assert mu_Xi.shape == (n, L, K)
    assert var_Xi.shape == (n, L, K)
    assert a_sigma.shape[0] == p and b_sigma.shape[0] == p
    assert Kmat.shape == (n, n)

    Mth, Me, Yw, C = xi_moment_terms(
        Y, mu_Theta, Sigma_Theta_list, mu_eta, Sigma_eta_list, mu_Xi, a_sigma, b_sigma
    )

    # Working matrix W = Kmat + diag(...); only its diagonal changes per slice.
    W = Kmat.clone()
    base_diag = W.diagonal().clone()  # diag(Kmat) as baseline

    for k in range(K):
        for r in range(L):
            # alpha_i = M_rr E[eta_ik^2]
            denom = torch.clamp(Mth[r, r] * Me[:, k, k], min=1e-12)
            invAlpha = torch.clamp(1.0 / denom, max=1e12)  # (n,)
            W.diagonal().copy_(base_diag + jitter + invAlpha)

            # right-hand side with second moments of Theta and eta
            own = Mth[r, r] * Me[:, k, k] * mu_Xi[:, r, k]
            bvec = mu_eta[:, k] * Yw[:, r] - (C[:, r, k] - own)  # (n,)
            Kb = Kmat @ bvec  # (n,)

            # One Cholesky factorisation per slice gives the mean and the exact
            # marginal variances diag(S), S = K - K W^{-1} K.
            Lw, info = torch.linalg.cholesky_ex(W)
            extra = jitter
            while int(info) != 0:
                extra *= 10.0
                W.diagonal().add_(extra)
                Lw, info = torch.linalg.cholesky_ex(W)
            mvec = Kb - Kmat @ torch.cholesky_solve(Kb.unsqueeze(-1), Lw).squeeze(-1)
            A = torch.linalg.solve_triangular(Lw, Kmat, upper=False)  # L^{-1} K
            vdiag = base_diag - (A * A).sum(0)

            # Variances must be non-negative; clamp numerical undershoot to 0.
            vdiag = torch.clamp(vdiag, min=0.0)

            # keep the coupling terms current for the next slice
            delta = mvec - mu_Xi[:, r, k]
            C += Mth[:, r][None, :, None] * (delta[:, None] * Me[:, k, :])[:, None, :]

            mu_Xi[:, r, k] = mvec
            var_Xi[:, r, k] = vdiag

    return mu_Xi, var_Xi


def xi_sigma_start(Y, Theta, eta):
    """scr.model.xi_sigma_start one spot at a time, with Lambda_i Lambda_i^T formed
    in full: the reference for the vectorised version."""
    n, p = Y.shape
    L, K = Theta.shape[1], eta.shape[1]
    AtA_inv = np.linalg.inv(Theta.T @ Theta)
    rank = np.linalg.matrix_rank(Theta)
    mu_Xi = np.zeros((n, L, K))
    var_Xi = np.zeros((n, L, K))
    for i in range(n):
        e2 = eta[i] @ eta[i]
        if e2 < 1e-12:
            continue
        z = AtA_inv @ Theta.T @ Y[i]
        resid = Y[i] - Theta @ z
        sig2 = resid @ resid / max(p - rank, 1)
        mu_Xi[i] = np.outer(z, eta[i]) / e2
        var_Xi[i] = np.outer(np.sqrt(sig2 * np.diag(AtA_inv)), np.abs(eta[i]) / e2) ** 2
    cov = np.cov(Y, rowvar=False)
    diffs = [np.diag(cov - (Theta @ mu_Xi[i]) @ (Theta @ mu_Xi[i]).T) for i in range(n)]
    return mu_Xi, var_Xi, np.median(np.vstack(diffs), axis=0)
