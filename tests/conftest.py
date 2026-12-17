"""Data shared by the tests."""

import numpy as np
import pytest
import torch

import scr
from scr.kernels import kernel_matrix


def simulate(n_side=20, p=10, ell=0.4, seed=0):
    """Small dataset drawn from the SCR model: 2 x 2 Matern 5/2 fields."""
    rng = np.random.default_rng(seed)
    g = np.linspace(-1.0, 1.0, n_side)
    xx, yy = np.meshgrid(g, g)
    S = np.c_[xx.ravel(), yy.ravel()]
    n = S.shape[0]
    chol = np.linalg.cholesky(kernel_matrix(S, ell=ell, kernel="matern52", jitter=1e-8))
    Xi = (chol @ rng.standard_normal((n, 4))).reshape(n, 2, 2)
    Theta = rng.normal(0.0, 1.0, (p, 2))
    Lam = np.einsum("gl,ilk->igk", Theta, Xi)
    Y = np.einsum("igk,ik->ig", Lam, rng.standard_normal((n, 2)))
    Y += np.sqrt(0.1) * rng.standard_normal((n, p))
    return Y, S


@pytest.fixture(scope="session")
def data():
    """Y, S and an initial state with L = K = 3."""
    Y, S = simulate()
    np.random.seed(0)
    init = scr.scr_init(
        Y,
        L=3,
        K=3,
        a_delta=(2.1, 3.1),
        b_delta=1.0,
        a0=2.0,
        b0=1.0,
        nu=3.0,
        device=scr.DEVICE,
        dtype=scr.DTYPE,
    )
    return torch.as_tensor(Y, device=scr.DEVICE, dtype=scr.DTYPE), S, init
