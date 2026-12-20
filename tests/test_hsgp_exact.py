"""The HSGP prior should be close to the exact GP it approximates."""

import warnings

import numpy as np
import pytest
import torch

import scr
from scr.hsgp import _clone_init, update_xi_hsgp
from scr.kernels import kernel_matrix
from reference import update_xi

KERNELS = ["se", "matern32", "matern52"]
LENGTHSCALES = [0.25, 0.5]
WIDE = 2.25  # a box wide enough that its zero boundary does not matter


@pytest.mark.parametrize(
    "kernel, c, m",
    [("se", 1.5, 7), ("matern32", 1.8, 16), ("matern52", 1.64, 11)],
)
def test_sizes_are_the_minimum(kernel, c, m):
    """c and m at ell / S = 0.4 from Riutort-Mayol et al. (2023, eqs. 18-23), c >= 1.5."""
    S = np.array([[-1.0, -1.0], [1.0, 1.0]])
    basis = scr.HSGPBasis(S, 0.4, kernel=kernel)
    np.testing.assert_allclose(basis.c_d, c)
    assert np.all(basis.m_d == m)


def test_given_sizes_are_kept_and_checked():
    """m and c are used as given; below their minimum they warn."""
    S = np.array([[-1.0, -1.0], [1.0, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        basis = scr.HSGPBasis(S, 0.4, m=20, c=(2.0, 2.2))
    assert basis.valid and basis.m == 400
    np.testing.assert_allclose(basis.c_d, (2.0, 2.2))
    for sizes in (dict(c=1.5), dict(m=12)):
        with pytest.warns(UserWarning, match="below its minimum"):
            assert not scr.HSGPBasis(S, 0.4, **sizes).valid


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("ell", LENGTHSCALES)
def test_kernel_matrix_close_to_exact(kernel, ell):
    """Phi diag(s) Phi^T against the exact covariance on a 30 x 30 grid."""
    g = np.linspace(-1.0, 1.0, 30)
    xx, yy = np.meshgrid(g, g)
    S = np.c_[xx.ravel(), yy.ravel()]
    basis = scr.HSGPBasis(S, ell, kernel=kernel, c=WIDE)
    err = np.abs(
        basis.kernel_matrix().cpu().numpy() - kernel_matrix(S, ell=ell, kernel=kernel)
    )
    assert err.max() < 0.05
    assert err.mean() < 0.002


def _xi_updates(data, kernel, ell, extra_m=0):
    """One exact and one HSGP update of Xi from the same variational state."""
    Y, S, init = data
    rule = scr.HSGPBasis(S, ell, kernel=kernel, c=WIDE)
    basis = scr.HSGPBasis(S, ell, kernel=kernel, c=WIDE, m=rule.m_d + extra_m)
    state = scr.cavi(Y, _clone_init(init), basis, max_iter=10, tol=0)["params"]

    def args():
        return (
            state["mu_Theta"],
            state["Sigma_Theta_list"],
            state["mu_eta"],
            state["Sigma_eta_list"],
            state["mu_Xi"].clone(),
            state["var_Xi"].clone(),
            state["a_sigma"],
            state["b_sigma"],
        )

    Kmat = torch.as_tensor(
        kernel_matrix(S, ell=ell, kernel=kernel), device=scr.DEVICE, dtype=scr.DTYPE
    )
    mean_exact, var_exact = update_xi(Y, Kmat, *args())
    mean_hsgp, var_hsgp = update_xi_hsgp(Y, basis, *args())
    rel_mean = torch.linalg.norm(mean_hsgp - mean_exact) / torch.linalg.norm(mean_exact)
    rel_var = torch.linalg.norm(var_hsgp - var_exact) / torch.linalg.norm(var_exact)
    return float(rel_mean), float(rel_var)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("ell", LENGTHSCALES)
def test_xi_update_close_to_exact(data, kernel, ell):
    """The HSGP update of Xi against the exact one, means and variances."""
    rel_mean, rel_var = _xi_updates(data, kernel, ell)
    assert rel_mean < 0.06
    assert rel_var < 0.05


@pytest.mark.parametrize("kernel", KERNELS)
def test_more_basis_functions_get_closer(data, kernel):
    """Ten more functions per axis bring the update closer to the exact one."""
    rule = _xi_updates(data, kernel, 0.25)
    more = _xi_updates(data, kernel, 0.25, extra_m=10)
    assert more[0] < rule[0]
    assert more[1] < rule[1]
