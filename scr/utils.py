"""Device and dtype defaults, seeding, a jittered SPD solve, and conversion to
NumPy and to correlations."""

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
    "cov2cor",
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


def cov2cor(Sigma):
    """R_jk = Sigma_jk / sqrt(Sigma_jj Sigma_kk), (p, p)."""
    Sigma = np.asarray(Sigma, dtype=float)
    d = np.sqrt(np.diag(Sigma))
    d[d <= 0] = np.inf
    R = Sigma.copy()
    R /= d[np.newaxis, :]
    R /= d[:, np.newaxis]
    R = np.clip(R, -1.0, 1.0)
    return R
