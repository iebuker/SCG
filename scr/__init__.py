"""Spatial covariance regression (SCR) and spatially co-expressed genes (SCGs)."""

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
    correlation_surfaces,
    ebh_qvalues,
    identify_scgs,
    variance_slope,
)
from .hsgp import HSGPBasis, check_basis, select_lengthscale

__version__ = "0.2.2"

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
    "variance_slope",
    "correlation_surfaces",
    "ebh_qvalues",
    "to_numpy",
    "elbo",
    "hsgp",
    "kernels",
    "HSGPBasis",
    "select_lengthscale",
    "check_basis",
    "__version__",
]
