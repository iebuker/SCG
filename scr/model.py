"""Mean-field CAVI for spatial covariance regression.

    y_i = Theta Xi_i eta_i + eps_i,  eta_i ~ N(0, I_K),  eps_i ~ N(0, diag(sigma^2)),

so y_i ~ N(0, Lambda_i Lambda_i^T + diag(sigma^2)) with Lambda_i = Theta Xi_i.
Theta (p, L) has the multiplicative gamma prior of Bhattacharya and Dunson
(2011) and each field Xi[:, r, k] a zero-mean GP prior. Each update sets one
block of q to its optimum given the others, so the ELBO never decreases.

mu_* and Sigma_* (or var_*) are variational means and covariances; a_*, b_* are
gamma shapes and rates, and inverse-gamma ones for sigma^2."""

import math

import numpy as np
import torch
from sklearn.decomposition import SparsePCA

from .utils import (
    DEVICE,
    DTYPE,
    frob,
    frob_array,
    l2,
    solve_spd,
)

__all__ = [
    "compute_M",
    "compute_Gamma_moments",
    "xi_moment_terms",
    "update_eta",
    "update_Theta",
    "update_phi",
    "update_delta",
    "update_sigma",
    "update_xi",
    "cavi",
    "scr_init",
]


def compute_M(mu_Theta, Sigma_Theta_list, a_sigma, b_sigma):
    """M = E[Theta^T diag(1 / sigma^2) Theta]
    = sum_g E[1 / sigma_g^2] (mu_g mu_g^T + Sigma_g), (L, L)."""
    p, L = mu_Theta.shape
    assert a_sigma.shape[0] == p
    assert b_sigma.shape[0] == p

    e_sigma_inv = a_sigma / b_sigma  # p

    # mean part: mu_Theta^T diag(e_sigma_inv) mu_Theta
    W = mu_Theta * e_sigma_inv.unsqueeze(1)  # p x L
    M = mu_Theta.T @ W  # L x L

    # variance part: sum_g e_sigma_inv[g] * Sigma_Theta[g] (vectorized)
    Sig_Theta = torch.stack(Sigma_Theta_list, dim=0)  # p x L x L
    M = M + torch.einsum("g,glm->lm", e_sigma_inv, Sig_Theta)

    return M


def xi_moment_terms(
    Y, mu_Theta, Sigma_Theta_list, mu_eta, Sigma_eta_list, mu_Xi, a_sigma, b_sigma
):
    """The terms that couple the slices of Xi in their updates:

        M (L, L)       sum_g E[1 / sigma_g^2] E[theta_g theta_g^T]
        Me (n, K, K)   E[eta_i eta_i^T]
        Yw (n, L)      sum_g E[1 / sigma_g^2] y_ig mu_g
        C (n, L, K)    M mu_Xi_i Me_i

    Slice (r, k) has precision alpha_i = M_rr Me_i,kk and linear term
    b_i = mu_eta_ik Yw_ir - (C_irk - alpha_i mu_Xi_irk). When the slice moves by d,
    C_i gains the outer product of M[:, r] and d_i Me_i[k, :]."""
    M = compute_M(mu_Theta, Sigma_Theta_list, a_sigma, b_sigma)
    Sig_e = torch.stack(Sigma_eta_list, dim=0)
    Me = Sig_e + mu_eta[:, :, None] * mu_eta[:, None, :]
    e_sig = a_sigma / b_sigma
    Yw = (Y * e_sig[None, :]) @ mu_Theta
    C = torch.einsum("rs,isk,ikj->irj", M, mu_Xi, Me)
    return M, Me, Yw, C


def compute_Gamma_moments(mu_eta, Sigma_eta_list, mu_Xi, var_Xi):
    """With Gamma_i = Xi_i eta_i, E[Gamma_i] = mu_Xi_i mu_eta_i as (n, L) and

        sum_i E[Gamma_i Gamma_i^T] = sum_i mu_Xi_i Me_i mu_Xi_i^T
            + diag_r(sum_ik var_Xi_irk Me_i,kk), (L, L),

    Me_i = E[eta_i eta_i^T]."""
    device = mu_eta.device

    n, K = mu_eta.shape
    _, L, K2 = mu_Xi.shape
    assert K2 == K

    # Second moment of eta per spot: M_eta[i] = Sigma_eta[i] + mu_eta[i] mu_eta[i]^T
    Sigma_eta = torch.stack(Sigma_eta_list, dim=0)  # (n, K, K)
    M_eta = Sigma_eta + mu_eta.unsqueeze(2) * mu_eta.unsqueeze(1)  # (n, K, K)

    # E[Gamma_i] = mu_Xi_i @ mu_eta_i
    E_Gamma = torch.einsum("ilk,ik->il", mu_Xi, mu_eta)  # (n, L)

    # E[Gamma Gamma^T] summed over spots: sum_i mu_Xi_i M_eta_i mu_Xi_i^T
    XiM = torch.einsum("ilk,ikm->ilm", mu_Xi, M_eta)  # (n, L, K)
    E_GtGamma = torch.einsum("ilm,ipm->lp", XiM, mu_Xi)  # (L, L)

    # diagonal addition: sum_i sum_k var_Xi[i,r,k] * M_eta[i,k,k]
    Mdiag = torch.diagonal(M_eta, dim1=1, dim2=2)  # (n, K)
    diag_corr = (var_Xi * Mdiag.unsqueeze(1)).sum(dim=(0, 2))  # (L,)
    idx = torch.arange(L, device=device)
    E_GtGamma[idx, idx] += diag_corr

    E_GtGamma = 0.5 * (E_GtGamma + E_GtGamma.T)
    return E_Gamma, E_GtGamma


def update_eta(
    Y, mu_Theta, Sigma_Theta_list, mu_Xi, var_Xi, a_sigma, b_sigma, prior_prec=None
):
    """eta_i ~ N(m_i, S_i), all spots at once, with

        S_i^{-1} = prior_prec + E[Xi_i^T M Xi_i],
        m_i = S_i mu_Xi_i^T mu_Theta^T diag(E[1 / sigma^2]) y_i,

    M as in compute_M. Returns the means (n, K) and a list of n covariances."""
    device = Y.device
    dtype = Y.dtype

    n, p = Y.shape
    p2, L = mu_Theta.shape
    assert p2 == p
    _, L2, K = mu_Xi.shape
    assert L2 == L
    assert var_Xi.shape == (n, L, K)
    assert a_sigma.shape[0] == p
    assert b_sigma.shape[0] == p

    e_sig = a_sigma / b_sigma
    M = compute_M(mu_Theta, Sigma_Theta_list, a_sigma, b_sigma)
    diag_M = torch.diagonal(M)

    if prior_prec is None:
        PriorPrec = torch.eye(K, device=device, dtype=dtype)
    else:
        PriorPrec = prior_prec
        assert PriorPrec.shape == (K, K)

    I_K = torch.eye(K, device=device, dtype=dtype)

    # All spots at once: Prec_i = PriorPrec + mu_Xi_i^T M mu_Xi_i
    #                            + diag(diag(M) @ var_Xi_i) + 1e-8 I
    Prec = torch.einsum("ilk,lm,imj->ikj", mu_Xi, M, mu_Xi)  # (n, K, K)
    trow = torch.einsum("l,ilk->ik", diag_M, var_Xi)  # (n, K)
    Prec = Prec + PriorPrec + 1e-8 * I_K
    Prec.diagonal(dim1=1, dim2=2).add_(trow)
    Prec = 0.5 * (Prec + Prec.transpose(1, 2))

    # Sigma_i = Prec_i^{-1} by one batched solve. As in solve_spd, spots whose
    # solve fails get diagonal jitter 1e-10, then 1e-9.
    I_b = I_K.expand(n, K, K)
    Sigma, info = torch.linalg.solve_ex(Prec, I_b)
    bad = info != 0
    eps = 1e-10
    tries = 1
    while bool(bad.any()):
        if tries >= 3:
            raise RuntimeError(
                f"update_eta: precision solve failed for {int(bad.sum())} spots"
            )
        P_bad = Prec[bad] + eps * I_K
        S_bad, info_bad = torch.linalg.solve_ex(P_bad, I_K.expand(P_bad.shape[0], K, K))
        idx = torch.nonzero(bad).squeeze(1)
        ok = info_bad == 0
        Sigma[idx[ok]] = S_bad[ok]
        bad = torch.zeros_like(bad)
        bad[idx[~ok]] = True
        eps *= 10.0
        tries += 1

    # mu_eta_i = Sigma_i mu_Xi_i^T mu_Theta^T diag(E[1/sigma^2]) y_i
    rhs_L = (Y * e_sig[None, :]) @ mu_Theta  # (n, L)
    v = torch.einsum("ilk,il->ik", mu_Xi, rhs_L)  # (n, K)
    mu_eta = torch.einsum("ikj,ij->ik", Sigma, v)  # (n, K)
    Sigma_eta_list = list(Sigma.unbind(0))

    return mu_eta, Sigma_eta_list


def update_Theta(
    Y,
    mu_eta,
    Sigma_eta_list,
    mu_Xi,
    var_Xi,
    a_phi,
    b_phi,
    a_delta,
    b_delta,
    a_sigma,
    b_sigma,
):
    """Row g of Theta: N(m_g, S_g), with

        S_g^{-1} = diag(E[phi_g] E[tau]) + E[1 / sigma_g^2] sum_i E[Gamma_i Gamma_i^T],
        m_g = S_g E[1 / sigma_g^2] sum_i y_ig E[Gamma_i].

    Returns the means (p, L) and a list of p covariances."""
    device = Y.device
    dtype = Y.dtype

    n, p = Y.shape
    n2, K = mu_eta.shape
    assert n2 == n
    _, L, K2 = mu_Xi.shape
    assert K2 == K

    assert a_phi.shape == b_phi.shape
    p2, L2 = a_phi.shape
    assert p2 == p and L2 == L
    assert a_sigma.shape[0] == p and b_sigma.shape[0] == p

    e_phi = a_phi / b_phi  # (p, L)
    e_delta = a_delta / b_delta  # (L,)
    e_tau = torch.cumprod(e_delta, dim=0)  # (L,)

    E_Gamma, E_GtGamma = compute_Gamma_moments(mu_eta, Sigma_eta_list, mu_Xi, var_Xi)

    mu_Theta = torch.zeros(p, L, device=device, dtype=dtype)
    Sigma_Theta_list = [None] * p

    I_L = torch.eye(L, device=device, dtype=dtype)

    for g in range(p):
        E_Dg = torch.diag(e_phi[g, :] * e_tau)  # (L, L)
        e_sig_inv_g = a_sigma[g] / b_sigma[g]

        Prec = E_Dg + e_sig_inv_g * E_GtGamma + 1e-8 * I_L
        Prec = 0.5 * (Prec + Prec.T)

        # Sigma_g = Prec^{-1}
        Sigma_g, _ = solve_spd(Prec, I_L, jitter=1e-10, symmetrize=False)

        mu_g = e_sig_inv_g * (E_Gamma.T @ Y[:, g])  # (L,)
        mu_g = Sigma_g @ mu_g

        mu_Theta[g, :] = mu_g
        Sigma_Theta_list[g] = Sigma_g

    return mu_Theta, Sigma_Theta_list


def update_phi(mu_Theta, Sigma_Theta_list, a_delta, b_delta, nu):
    """phi_gr ~ Ga((nu + 1) / 2, (nu + E[tau_r] E[theta_gr^2]) / 2)."""
    device = mu_Theta.device
    dtype = mu_Theta.dtype

    p, L = mu_Theta.shape
    a_phi = torch.full((p, L), (nu + 1.0) / 2.0, device=device, dtype=dtype)

    e_tau = torch.cumprod(a_delta / b_delta, dim=0)  # (L,)

    b_phi = torch.zeros(p, L, device=device, dtype=dtype)
    for g in range(p):
        diag_Sg = torch.diagonal(Sigma_Theta_list[g])  # (L,)
        e_theta2 = mu_Theta[g, :] ** 2 + diag_Sg
        b_phi[g, :] = 0.5 * (nu + e_theta2 * e_tau)

    return a_phi, b_phi


def update_delta(mu_Theta, Sigma_Theta_list, a_phi, b_phi, a_delta_prior, b_delta):
    """delta_h ~ Ga(a_h + p (L - h + 1) / 2, 1 + sum_{r >= h} H_r tau_r^{(h)} / 2),
    H_r = sum_g E[phi_gr] E[theta_gr^2] and tau_r^{(h)} = prod_{m <= r, m != h}
    E[delta_m], one h after another. a_delta_prior holds the prior shapes a_h, not
    the current ones."""
    device = mu_Theta.device
    dtype = mu_Theta.dtype

    p, L = mu_Theta.shape
    e_phi = a_phi / b_phi  # (p, L)

    diagS = torch.stack(
        [torch.diagonal(Sigma_Theta_list[g]) for g in range(p)], dim=0
    )  # (p, L)

    E_theta2 = mu_Theta**2 + diagS  # (p, L)
    H = (e_phi * E_theta2).sum(dim=0)  # (L,)

    # Posterior shape: depends only on dimensions, so recompute from the prior.
    counts = torch.arange(L, 0, -1, device=device, dtype=dtype)  # L, L-1, ..., 1
    new_a_delta = a_delta_prior + 0.5 * p * counts

    # Sequential update of the rates.
    new_b_delta = b_delta.clone()
    for h in range(L):
        e_delta = new_a_delta / new_b_delta  # current variational means
        e_excl = e_delta.clone()
        e_excl[h] = 1.0
        # tau_excl[r] = prod_{m<=r, m!=h} E[delta_m]  (= E[tau_r] / E[delta_h])
        tau_excl = torch.cumprod(e_excl, dim=0)
        suffix_h = torch.dot(H[h:], tau_excl[h:])
        new_b_delta[h] = 1.0 + 0.5 * suffix_h

    return new_a_delta, new_b_delta


def update_sigma(
    Y, mu_Theta, Sigma_Theta_list, mu_eta, Sigma_eta_list, mu_Xi, var_Xi, a0, b0
):
    """sigma_g^2 ~ InvGa(a0 + n / 2, b0 + RSS_g / 2), with

    RSS_g = sum_i E[(y_ig - theta_g^T Gamma_i)^2]
          = sum_i y_ig^2 - 2 sum_i y_ig mu_g^T E[Gamma_i]
            + tr(E[theta_g theta_g^T] sum_i E[Gamma_i Gamma_i^T])."""
    device = Y.device
    dtype = Y.dtype

    n, p = Y.shape
    p2, L = mu_Theta.shape
    assert p2 == p
    n2, K = mu_eta.shape
    assert n2 == n

    if a0.numel() == 1:
        a0 = a0[0] * torch.ones(p, device=device, dtype=dtype)
    if b0.numel() == 1:
        b0 = b0[0] * torch.ones(p, device=device, dtype=dtype)
    assert a0.shape[0] == p and b0.shape[0] == p

    a_sigma = a0 + 0.5 * float(n) * torch.ones(p, device=device, dtype=dtype)

    # Second moment of eta per spot: M_eta[i] = Sigma_eta[i] + mu_eta[i] mu_eta[i]^T
    Sigma_eta = torch.stack(Sigma_eta_list, dim=0)  # (n, K, K)
    M_eta = Sigma_eta + mu_eta.unsqueeze(2) * mu_eta.unsqueeze(1)  # (n, K, K)

    # G_sum = sum_i E[Gamma_i Gamma_i^T]   (Gamma_i = Xi_i eta_i)
    XiM = torch.einsum("ilk,ikm->ilm", mu_Xi, M_eta)  # (n, L, K)
    G_sum = torch.einsum("ilm,ipm->lp", XiM, mu_Xi)  # (L, L), sums over spots
    Mdiag = torch.diagonal(M_eta, dim1=1, dim2=2)  # (n, K)
    diag_corr = (var_Xi * Mdiag.unsqueeze(1)).sum(dim=(0, 2))  # (L,)
    idx = torch.arange(L, device=device)
    G_sum[idx, idx] += diag_corr

    # E[Gamma_i] = Xi_i eta_i
    XiEta = torch.einsum("ilk,ik->il", mu_Xi, mu_eta)  # (n, L)

    # Quadratic term per gene: sum_i tr(E[theta_g theta_g^T] E[Gamma_i Gamma_i^T])
    #   = mu_g^T G_sum mu_g + tr(Sigma_Theta_g G_sum)
    Sig_Theta = torch.stack(Sigma_Theta_list, dim=0)  # (p, L, L)
    quad = (mu_Theta @ G_sum * mu_Theta).sum(dim=1) + (Sig_Theta * G_sum).sum(
        dim=(1, 2)
    )  # (p,)

    # Cross term per gene: sum_i 2 Y[i,g] mu_g^T E[Gamma_i]
    C = Y.T @ XiEta  # (p, L)
    cross = 2.0 * (mu_Theta * C).sum(dim=1)  # (p,)

    ySq = (Y * Y).sum(dim=0)  # (p,)
    rss = ySq - cross + quad  # (p,)

    b_sigma = b0 + 0.5 * rss

    return a_sigma, b_sigma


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


def cavi(
    Y,
    Kmat,
    init,
    max_iter=500,
    min_iter=10,
    tol=0.0,
    verbose=True,
    basis=None,
    xi_store=None,
    track_elbo=False,
):
    """max_iter sweeps of CAVI, in the order eta, Theta, phi, delta, Xi, sigma^2.

    Y: (n, p), on the device and dtype of init (scr.scr_init). init["a_delta"] must
    be the prior shapes of delta. The fields use the HSGP prior of basis
    (scr.HSGPBasis) or, without one, the exact prior covariance Kmat (n, n).

    trace["L2_rel"] is the relative change of the means of Theta, Xi and
    1 / sigma^2 in a sweep. It becomes small long before the fitted correlations
    settle, so by default (tol = 0) it does not stop the loop; with tol > 0 the loop
    stops after three sweeps in a row at or below tol, from min_iter on.

    With a basis, xi_store receives E[beta_rk] and the Cholesky factor of its
    precision at the last sweep, and track_elbo records the ELBO every sweep (True)
    or every track_elbo-th one. Returns {"params": ..., "trace": ...}."""
    with torch.no_grad():
        mu_Theta = init["mu_Theta"]
        mu_eta = init["mu_eta"]
        Sigma_Theta_list = init["Sigma_Theta_list"]
        Sigma_eta_list = init["Sigma_eta_list"]
        mu_Xi = init["mu_Xi"]
        var_Xi = init["var_Xi"]
        a_sigma = init["a_sigma"]
        b_sigma = init["b_sigma"]
        a_phi = init["a_phi"]
        b_phi = init["b_phi"]
        a_delta = init["a_delta"]
        b_delta = init["b_delta"]
        a_delta_prior = init["a_delta"]
        nu = init["nu"]
        a0 = init["a0"]
        b0 = init["b0"]
        prior_prec = init.get("prior_prec", None)

        _store = {}
        trace = {
            "iter": [],
            "L2_rel": [],
            "d_eta": [],
            "d_theta": [],
            "d_phi": [],
            "d_delta": [],
            "d_xi": [],
            "d_sigma": [],
            "max_delta": [],
        }

        # consecutive sweeps at or below tol
        num_good = 0

        for it in range(1, max_iter + 1):
            mu_eta_old = mu_eta.clone()
            mu_Theta_old = mu_Theta.clone()
            mu_Xi_old = mu_Xi.clone()

            E_phi_old = a_phi / b_phi
            E_delta_old = a_delta / b_delta
            E_sig_old = a_sigma / b_sigma

            # eta
            mu_eta, Sigma_eta_list = update_eta(
                Y,
                mu_Theta,
                Sigma_Theta_list,
                mu_Xi,
                var_Xi,
                a_sigma,
                b_sigma,
                prior_prec=prior_prec,
            )

            # Theta
            mu_Theta, Sigma_Theta_list = update_Theta(
                Y,
                mu_eta,
                Sigma_eta_list,
                mu_Xi,
                var_Xi,
                a_phi,
                b_phi,
                a_delta,
                b_delta,
                a_sigma,
                b_sigma,
            )

            # phi
            a_phi, b_phi = update_phi(mu_Theta, Sigma_Theta_list, a_delta, b_delta, nu)

            # delta
            a_delta, b_delta = update_delta(
                mu_Theta, Sigma_Theta_list, a_phi, b_phi, a_delta_prior, b_delta
            )

            # xi
            if basis is None:
                mu_Xi, var_Xi = update_xi(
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
                )
            else:
                from .hsgp import update_xi_hsgp

                mu_Xi, var_Xi = update_xi_hsgp(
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
                    store=xi_store if xi_store is not None else _store,
                )

            # sigma
            a_sigma, b_sigma = update_sigma(
                Y,
                mu_Theta,
                Sigma_Theta_list,
                mu_eta,
                Sigma_eta_list,
                mu_Xi,
                var_Xi,
                a0,
                b0,
            )

            d_eta = frob(mu_eta - mu_eta_old).item()
            d_theta = frob(mu_Theta - mu_Theta_old).item()
            d_xi = frob_array(mu_Xi, mu_Xi_old).item()

            E_phi = a_phi / b_phi
            E_delta = a_delta / b_delta
            E_sig = a_sigma / b_sigma

            d_phi = frob(E_phi - E_phi_old).item()
            d_delta = l2(E_delta - E_delta_old).item()
            d_sigma = l2(E_sig - E_sig_old).item()

            max_delta = max(d_eta, d_theta, d_xi, d_phi, d_delta, d_sigma)

            numerator = d_theta**2 + d_xi**2 + d_sigma**2
            theta_sqrt = frob(mu_Theta_old).item()
            xi_sqrt = torch.linalg.norm(mu_Xi_old).item()
            sig_sqrt = l2(E_sig_old).item()
            denominator = theta_sqrt**2 + xi_sqrt**2 + sig_sqrt**2
            agg_metric = math.sqrt(numerator / denominator) if denominator > 0 else 0.0

            if verbose:
                msg = (
                    f"iter {it}"
                    f" | L2_rel = {agg_metric:.3e}"
                    f" | max_d = {max_delta:.1e}"
                    f" | d_eta = {d_eta:.1e}"
                    f", d_theta = {d_theta:.1e}"
                    f", d_phi = {d_phi:.1e}"
                    f", d_delta = {d_delta:.1e}"
                    f", d_xi = {d_xi:.1e}"
                    f", d_sigma = {d_sigma:.1e}"
                )
                print(msg, flush=True)

            trace["iter"].append(it)
            trace["L2_rel"].append(agg_metric)
            trace["d_eta"].append(d_eta)
            trace["d_theta"].append(d_theta)
            trace["d_phi"].append(d_phi)
            trace["d_delta"].append(d_delta)
            trace["d_xi"].append(d_xi)
            trace["d_sigma"].append(d_sigma)
            trace["max_delta"].append(max_delta)
            stop = False
            if it >= min_iter:
                if agg_metric <= tol:
                    num_good += 1
                else:
                    num_good = 0
                stop = num_good >= 3

            if track_elbo and basis is not None:
                every = 1 if track_elbo is True else max(int(track_elbo), 1)
                if it % every == 0 or it == max_iter or stop:
                    from .elbo import elbo_hsgp

                    st = dict(
                        mu_Theta=mu_Theta,
                        Sigma_Theta_list=Sigma_Theta_list,
                        mu_eta=mu_eta,
                        Sigma_eta_list=Sigma_eta_list,
                        mu_Xi=mu_Xi,
                        var_Xi=var_Xi,
                        a_phi=a_phi,
                        b_phi=b_phi,
                        a_delta=a_delta,
                        b_delta=b_delta,
                        a_delta_prior=a_delta_prior,
                        a_sigma=a_sigma,
                        b_sigma=b_sigma,
                        a0=a0,
                        b0=b0,
                        nu=nu,
                    )
                    store_now = xi_store if xi_store is not None else _store
                    trace.setdefault("elbo", []).append(
                        elbo_hsgp(Y, st, basis, store_now)
                    )
                    trace.setdefault("elbo_iter", []).append(it)

            if stop:
                if verbose:
                    print(
                        f">> stopping at iter {it} because agg_metric <= tol "
                        f"for {num_good} consecutive iterations "
                        f"(agg_metric={agg_metric:.3e}, tol={tol}, min_iter={min_iter})"
                    )
                break

        params = {
            "mu_eta": mu_eta,
            "Sigma_eta_list": Sigma_eta_list,
            "mu_Theta": mu_Theta,
            "Sigma_Theta_list": Sigma_Theta_list,
            "a_phi": a_phi,
            "b_phi": b_phi,
            "a_delta": a_delta,
            "b_delta": b_delta,
            "mu_Xi": mu_Xi,
            "var_Xi": var_Xi,
            "a_sigma": a_sigma,
            "b_sigma": b_sigma,
        }

        return {"params": params, "trace": trace}


def scr_init(
    Y,
    L,
    K,
    a_delta,
    b_delta,
    a0,
    b0,
    nu,
    spca_center=True,
    spca_alpha=1.0,
    spca_ridge_alpha=0.01,
    device=None,
    dtype=None,
):
    """The initial state for scr.cavi from a sparse PCA of Y (n, p), K <= L.

    Scores scaled to unit SD, with the scale moved to the loadings, give mu_Theta
    (p, L) and, from their first K columns, mu_eta (n, K). With z_i the least-squares
    scores of y_i on mu_Theta, Xi_i starts at z_i eta_i^T / ||eta_i||^2 with variances
    from the residuals, and sigma^2 at the median over spots of diag(cov(Y) -
    Lambda_i Lambda_i^T). One update each of Theta and eta makes them consistent.

    a_delta holds the prior shapes of delta, (a1, a2) or one per column; b_delta is
    only the starting rate of q(delta), whose prior rate is 1. a0, b0 and nu are the
    priors of sigma^2 and phi. spca_* go to sklearn's SparsePCA."""
    if device is None:
        device = DEVICE
    if dtype is None:
        dtype = DTYPE

    Y = np.asarray(Y, dtype=float)
    N, p = Y.shape
    if K > L:
        raise ValueError("K must be <= L for this initialization (scores[:, :K]).")

    a_phi_np = np.full((p, L), nu / 2.0, dtype=float)
    b_phi_np = np.full((p, L), nu / 2.0, dtype=float)

    a_delta = np.asarray(a_delta, dtype=float)
    if a_delta.size == 2:
        a1, a2 = a_delta
        a_delta_np = np.empty(L, dtype=float)
        a_delta_np[0] = a1
        a_delta_np[1:] = a2
    elif a_delta.size == L:
        a_delta_np = a_delta
    else:
        raise ValueError("a_delta must be length-2 or length-L.")

    b_delta = np.asarray(b_delta, dtype=float)
    if b_delta.size == 1:
        b_delta_np = np.full(L, b_delta.item(), dtype=float)
    elif b_delta.size == L:
        b_delta_np = b_delta
    else:
        raise ValueError("b_delta must be scalar or length-L.")

    if spca_center:
        Y_center = Y - Y.mean(axis=0, keepdims=True)
    else:
        Y_center = Y

    spca = SparsePCA(
        n_components=L, alpha=spca_alpha, ridge_alpha=spca_ridge_alpha, n_jobs=-1
    )
    scores = spca.fit_transform(Y_center)  # N x L
    Theta = spca.components_.T  # p x L

    for col in range(L):
        col_std = scores[:, col].std(ddof=1)
        if col_std < 1e-12:
            continue
        scores[:, col] /= col_std
        Theta[:, col] *= col_std

    mu_Theta_np = Theta  # p x L
    mu_eta_np = scores[:, :K]  # N x K

    Y_GN = Y.T  # p x N

    AtA = mu_Theta_np.T @ mu_Theta_np  # L x L
    TtY = mu_Theta_np.T @ Y_GN  # L x N

    try:
        L_AtA = np.linalg.cholesky(AtA)
        AtA_inv = np.linalg.solve(L_AtA.T, np.linalg.solve(L_AtA, np.eye(L)))
    except np.linalg.LinAlgError:
        AtA_inv = np.linalg.inv(AtA)

    mu_Xi_np = np.zeros((N, L, K), dtype=float)
    var_Xi_np = np.zeros((N, L, K), dtype=float)

    rank_Theta = np.linalg.matrix_rank(mu_Theta_np)

    for i in range(N):
        etai = mu_eta_np[i, :]  # K
        e2 = np.dot(etai, etai)
        if e2 < 1e-12:
            continue

        zi = AtA_inv @ TtY[:, i]  # L

        resid = Y_GN[:, i] - mu_Theta_np @ zi  # p
        # guard against p == rank(Theta) (e.g. p == L) -> zero denominator
        sig2_i = np.dot(resid, resid) / max(p - rank_Theta, 1)

        var_z_diag = sig2_i * np.diag(AtA_inv)  # L

        Xi_i = np.outer(zi, etai) / e2
        mu_Xi_np[i, :, :] = Xi_i

        se_r = np.sqrt(var_z_diag)  # L
        se_mat = np.outer(se_r, np.abs(etai) / e2)
        var_Xi_np[i, :, :] = se_mat**2

    YTY = np.cov(Y, rowvar=False)  # p x p

    diff_list = []
    for i in range(N):
        Lambda_i = mu_Theta_np @ mu_Xi_np[i, :, :]  # p x K
        LambdaLambdaT = Lambda_i @ Lambda_i.T  # p x p
        diff_diag = np.diag(YTY - LambdaLambdaT)  # p
        diff_list.append(diff_diag)

    qq = np.vstack(diff_list)  # N x p
    sigma_est = np.median(qq, axis=0)  # p

    sigma_est = np.maximum(sigma_est, 1e-8)

    a_sigma_scalar = a0 + N / 2.0
    a_sigma_np = np.full(p, a_sigma_scalar, dtype=float)

    b_sigma_np = a_sigma_np * sigma_est

    Y_torch = torch.as_tensor(Y, device=device, dtype=dtype)
    mu_Theta_t = torch.as_tensor(mu_Theta_np, device=device, dtype=dtype)
    mu_eta_t = torch.as_tensor(mu_eta_np, device=device, dtype=dtype)
    mu_Xi_t = torch.as_tensor(mu_Xi_np, device=device, dtype=dtype)
    var_Xi_t = torch.as_tensor(var_Xi_np, device=device, dtype=dtype)
    a_phi_t = torch.as_tensor(a_phi_np, device=device, dtype=dtype)
    b_phi_t = torch.as_tensor(b_phi_np, device=device, dtype=dtype)
    a_delta_t = torch.as_tensor(a_delta_np, device=device, dtype=dtype)
    b_delta_t = torch.as_tensor(b_delta_np, device=device, dtype=dtype)
    a_sigma_t = torch.as_tensor(a_sigma_np, device=device, dtype=dtype)
    b_sigma_t = torch.as_tensor(b_sigma_np, device=device, dtype=dtype)
    a0_t = torch.tensor([float(a0)], device=device, dtype=dtype)
    b0_t = torch.tensor([float(b0)], device=device, dtype=dtype)
    prior_prec_t = torch.eye(K, device=device, dtype=dtype)

    Sigma_eta_list = [torch.eye(K, device=device, dtype=dtype) for _ in range(N)]

    mu_Theta_t, Sigma_Theta_list = update_Theta(
        Y_torch,
        mu_eta_t,
        Sigma_eta_list,
        mu_Xi_t,
        var_Xi_t,
        a_phi_t,
        b_phi_t,
        a_delta_t,
        b_delta_t,
        a_sigma_t,
        b_sigma_t,
    )

    mu_eta_t, Sigma_eta_list = update_eta(
        Y_torch,
        mu_Theta_t,
        Sigma_Theta_list,
        mu_Xi_t,
        var_Xi_t,
        a_sigma_t,
        b_sigma_t,
        prior_prec=prior_prec_t,
    )

    init = {
        "mu_eta": mu_eta_t,
        "Sigma_eta_list": Sigma_eta_list,
        "mu_Theta": mu_Theta_t,
        "Sigma_Theta_list": Sigma_Theta_list,
        "a_phi": a_phi_t,
        "b_phi": b_phi_t,
        "a_delta": a_delta_t,
        "b_delta": b_delta_t,
        "mu_Xi": mu_Xi_t,
        "var_Xi": var_Xi_t,
        "a_sigma": a_sigma_t,
        "b_sigma": b_sigma_t,
        "a0": a0_t,
        "b0": b0_t,
        "prior_prec": prior_prec_t,
        "nu": float(nu),
    }

    return init
