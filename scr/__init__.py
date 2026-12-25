"""Spatial covariance regression and spatially co-expressed genes."""

from .model import (
    cavi,
    compute_Gamma_moments,
    compute_M,
    scr_init,
    update_delta,
    update_eta,
    update_phi,
    update_sigma,
    update_Theta,
)
from .utils import (
    DEVICE,
    DTYPE,
    cov2cor,
    frob,
    frob_array,
    l2,
    set_seed,
    solve_spd,
    to_numpy,
)
from . import elbo, hsgp, kernels
from .simulate import simulate_modules
from .heldout import (
    bh_qvalues,
    correlation_surfaces,
    identify_scgs,
    split_statistic,
)
from .hsgp import HSGPBasis, check_basis, select_lengthscale

__version__ = "0.3.0"

__all__ = [
    "DEVICE",
    "DTYPE",
    "solve_spd",
    "compute_M",
    "compute_Gamma_moments",
    "frob",
    "frob_array",
    "l2",
    "set_seed",
    "update_eta",
    "update_Theta",
    "update_phi",
    "update_delta",
    "update_sigma",
    "cavi",
    "scr_init",
    "cov2cor",
    "simulate_modules",
    "identify_scgs",
    "split_statistic",
    "correlation_surfaces",
    "bh_qvalues",
    "to_numpy",
    "elbo",
    "hsgp",
    "kernels",
    "HSGPBasis",
    "select_lengthscale",
    "check_basis",
    "__version__",
]
