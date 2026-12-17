"""Device and dtype defaults, seeding, a jittered SPD solve, conversion to NumPy
and draws from the mean-field posterior."""

import random

import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DTYPE = torch.float64  # the CAVI solves need double precision

__all__ = [
    "DEVICE",
    "DTYPE",
    "solve_spd",
    "frob",
    "frob_array",
    "l2",
    "set_seed",
    "to_numpy",
    "sample_theta",
    "sample_xi",
    "sample_sigma2",
]


def frob(A):
    """||A||_F."""
    return torch.linalg.norm(A)


def frob_array(A, B):
    """||A - B||_F, the change of a parameter block between sweeps."""
    return torch.linalg.norm(A - B)


def l2(x):
    """||x||_2."""
    return torch.linalg.norm(x)


def set_seed(seed, deterministic=False):
    """Seed the Python, NumPy and PyTorch generators. deterministic=True also asks
    PyTorch for deterministic algorithms, which is slower and may raise."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def solve_spd(A, B, jitter=1e-8, max_tries=3, symmetrize=False):
    """X = A^{-1} B for SPD A (d, d), and the matrix solved. A failed solve is
    retried with jitter on the diagonal, 10 times larger at each attempt."""
    if symmetrize:
        A = 0.5 * (A + A.T)

    eps = 0.0
    last_err = None

    for _ in range(max_tries):
        if eps == 0.0:
            A_work = A
        else:
            A_work = A.clone()
            diag = A_work.diagonal()
            diag.add_(eps)

        try:
            X = torch.linalg.solve(A_work, B)
            return X, A_work
        except RuntimeError as e:
            last_err = e
            eps = jitter if eps == 0.0 else eps * 10.0

    raise RuntimeError(f"solve_spd failed after {max_tries} attempts: {last_err}")


def to_numpy(x):
    """Tensors, or nested lists of them, as NumPy arrays; anything else unchanged."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    elif isinstance(x, (list, tuple)):
        return np.array([to_numpy(xx) for xx in x])
    else:
        return x


def sample_theta(mu_Theta, var_Theta, S):
    """S draws of Theta (S, p, L), entries independent N(mu_Theta, var_Theta)."""
    eps = np.random.randn(S, *mu_Theta.shape)
    return mu_Theta[None, :, :] + eps * np.sqrt(var_Theta)[None, :, :]


def sample_xi(mu_Xi, var_Xi, S):
    """S draws of Xi (S, n, L, K), entries independent N(mu_Xi, var_Xi). These are
    marginal at each spot; joint draws of a field need xi_store (scr.hsgp)."""
    eps = np.random.randn(S, *mu_Xi.shape)
    return mu_Xi[None, :, :, :] + eps * np.sqrt(var_Xi)[None, :, :, :]


def sample_sigma2(a_sigma, b_sigma, S):
    """S draws of sigma^2 (S, p): 1 / sigma_g^2 ~ Ga(a_sigma_g, rate b_sigma_g)."""
    prec = np.random.gamma(
        shape=a_sigma[None, :],
        scale=1.0 / b_sigma[None, :],
        size=(S, a_sigma.shape[0]),
    )
    return 1.0 / prec
