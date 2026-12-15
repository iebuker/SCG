"""Evidence lower bound (ELBO) for the HSGP version of SCR.

Model
-----
    y_i | Theta, Xi_i, eta_i, sigma^2 ~ N(Theta Xi_i eta_i, diag(sigma^2))
    eta_i ~ N(0, I_K)
    Xi[:, r, k] = Phi beta_rk,  beta_rk ~ N(0, diag(prior_var))      (HSGP)
    theta_gr | phi, tau ~ N(0, 1 / (phi_gr tau_r)),  tau_r = prod_{h<=r} delta_h
    phi_gr ~ Gamma(nu/2, nu/2),  delta_h ~ Gamma(a_h, 1)
    sigma_g^2 ~ InvGamma(a0, b0)

Mean-field factors: Gaussian for eta_i, theta_g and beta_rk (full covariances),
Gamma for phi and delta, inverse-gamma for sigma^2.

ELBO = E_q[log p(Y | .)] - sum KL(q || prior) over eta, beta, phi, delta, sigma^2
       + E_q[log p(Theta | phi, tau)] + H[q(Theta)].
All terms are closed form.
"""

import math

import torch

__all__ = ["elbo_hsgp", "kl_gamma"]


def kl_gamma(a, b, a0, b0):
    """KL( Gamma(a, rate b) || Gamma(a0, rate b0) ), elementwise."""
    dg = torch.special.digamma
    return ((a - a0) * dg(a) - torch.lgamma(a) + torch.lgamma(a0)
            + a0 * (torch.log(b) - torch.log(b0)) + a * (b0 - b) / b)


def elbo_hsgp(Y, st, basis, xi_store, return_parts=False):
    """ELBO of the current variational state.

    ``st`` holds the cavi state keys (mu_Theta, Sigma_Theta_list, mu_eta,
    Sigma_eta_list, mu_Xi, var_Xi, a_phi, b_phi, a_delta, b_delta,
    a_delta_prior, a_sigma, b_sigma, a0, b0, nu). ``xi_store[(r, k)]`` holds
    (E[beta_rk], L_rk) with posterior precision L L^T, as written by
    :func:`scr.hsgp.update_xi_hsgp`.
    """
    dg = torch.special.digamma
    n, p = Y.shape
    mu_T, mu_eta = st["mu_Theta"], st["mu_eta"]
    L = mu_T.shape[1]
    K = mu_eta.shape[1]
    Sig_T = torch.stack(st["Sigma_Theta_list"])  # (p, L, L)
    Sig_eta = torch.stack(st["Sigma_eta_list"])  # (n, K, K)
    mu_X, v_X = st["mu_Xi"], st["var_Xi"]
    a_s, b_s = st["a_sigma"], st["b_sigma"]
    dtype, dev = Y.dtype, Y.device
    two_pi = torch.tensor(2 * math.pi, dtype=dtype, device=dev)

    # ---- expected log-likelihood ----
    M_eta = Sig_eta + mu_eta[:, :, None] * mu_eta[:, None, :]
    XiM = torch.einsum("ilk,ikm->ilm", mu_X, M_eta)
    G = torch.einsum("ilm,ipm->lp", XiM, mu_X)
    idx = torch.arange(L, device=dev)
    G[idx, idx] += (v_X * torch.diagonal(M_eta, dim1=1, dim2=2)[:, None, :]).sum((0, 2))
    EG = torch.einsum("ilk,ik->il", mu_X, mu_eta)
    quad = ((mu_T @ G) * mu_T).sum(1) + (Sig_T * G).sum((1, 2))
    cross = 2.0 * (mu_T * (Y.T @ EG)).sum(1)
    rss = (Y * Y).sum(0) - cross + quad
    e_sig = a_s / b_s
    elog_s2 = torch.log(b_s) - dg(a_s)
    ell = (-0.5 * n * torch.log(two_pi) - 0.5 * n * elog_s2 - 0.5 * e_sig * rss).sum()

    # ---- eta ----
    tr = torch.diagonal(Sig_eta, dim1=1, dim2=2).sum(1)
    kl_eta = 0.5 * (tr + (mu_eta**2).sum(1) - K - torch.linalg.slogdet(Sig_eta)[1]).sum()

    # ---- HSGP coefficients ----
    S = basis.prior_var
    kl_beta = torch.zeros((), dtype=dtype, device=dev)
    eye = torch.eye(S.numel(), dtype=dtype, device=dev)
    for (mb, Lc) in xi_store.values():
        Linv = torch.linalg.solve_triangular(Lc, eye, upper=False)
        diagV = (Linv * Linv).sum(0)
        logdetP = 2.0 * torch.log(torch.diagonal(Lc)).sum()
        kl_beta = kl_beta + 0.5 * ((diagV / S).sum() + (mb * mb / S).sum() - S.numel()
                                   + torch.log(S).sum() + logdetP)

    # ---- Theta with multiplicative-gamma shrinkage ----
    a_phi, b_phi = st["a_phi"], st["b_phi"]
    a_d, b_d = st["a_delta"], st["b_delta"]
    E_t2 = mu_T**2 + torch.diagonal(Sig_T, dim1=1, dim2=2)
    elog_phi = dg(a_phi) - torch.log(b_phi)
    elog_tau = torch.cumsum(dg(a_d) - torch.log(b_d), 0)
    e_tau = torch.cumprod(a_d / b_d, 0)
    elogp_T = (-0.5 * torch.log(two_pi) + 0.5 * elog_phi + 0.5 * elog_tau[None, :]
               - 0.5 * (a_phi / b_phi) * e_tau[None, :] * E_t2).sum()
    H_T = (0.5 * L * (1.0 + torch.log(two_pi)) + 0.5 * torch.linalg.slogdet(Sig_T)[1]).sum()

    half_nu = torch.tensor(st["nu"] / 2.0, dtype=dtype, device=dev)
    kl_phi = kl_gamma(a_phi, b_phi, half_nu, half_nu).sum()
    kl_delta = kl_gamma(a_d, b_d, st["a_delta_prior"], torch.ones_like(b_d)).sum()
    a0 = st["a0"].expand(p) if st["a0"].numel() == 1 else st["a0"]
    b0 = st["b0"].expand(p) if st["b0"].numel() == 1 else st["b0"]
    kl_sig = kl_gamma(a_s, b_s, a0, b0).sum()

    total = ell - kl_eta - kl_beta + elogp_T + H_T - kl_phi - kl_delta - kl_sig
    if return_parts:
        return total.item(), dict(ell=ell.item(), kl_eta=kl_eta.item(), kl_beta=kl_beta.item(),
                                  elogp_T=elogp_T.item(), H_T=H_T.item(), kl_phi=kl_phi.item(),
                                  kl_delta=kl_delta.item(), kl_sig=kl_sig.item())
    return total.item()
