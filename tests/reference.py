"""Dense reference implementations for the tests."""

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
    """Update Xi under the exact GP prior with covariance Kmat, (n, n)."""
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

    W = Kmat.clone()
    base_diag = W.diagonal().clone()

    for k in range(K):
        for r in range(L):
            denom = torch.clamp(Mth[r, r] * Me[:, k, k], min=1e-12)
            invAlpha = torch.clamp(1.0 / denom, max=1e12)  # (n,)
            W.diagonal().copy_(base_diag + jitter + invAlpha)

            own = Mth[r, r] * Me[:, k, k] * mu_Xi[:, r, k]
            bvec = mu_eta[:, k] * Yw[:, r] - (C[:, r, k] - own)  # (n,)
            Kb = Kmat @ bvec  # (n,)

            Lw, info = torch.linalg.cholesky_ex(W)
            extra = jitter
            while int(info) != 0:
                extra *= 10.0
                W.diagonal().add_(extra)
                Lw, info = torch.linalg.cholesky_ex(W)
            mvec = Kb - Kmat @ torch.cholesky_solve(Kb.unsqueeze(-1), Lw).squeeze(-1)
            A = torch.linalg.solve_triangular(Lw, Kmat, upper=False)
            vdiag = base_diag - (A * A).sum(0)

            vdiag = torch.clamp(vdiag, min=0.0)

            delta = mvec - mu_Xi[:, r, k]
            C += Mth[:, r][None, :, None] * (delta[:, None] * Me[:, k, :])[:, None, :]

            mu_Xi[:, r, k] = mvec
            var_Xi[:, r, k] = vdiag

    return mu_Xi, var_Xi


def xi_sigma_start(Y, Theta, eta):
    """scr.model.xi_sigma_start, one spot at a time."""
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
