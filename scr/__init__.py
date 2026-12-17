"""Spatial covariance regression (SCR) and spatially co-expressed genes (SCGs)."""

from .analysis import (
    classify_edges,
    cov2cor,
    simulate_data_cov,
)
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
    update_xi,
)
from .utils import (
    DEVICE,
    DTYPE,
    frob,
    frob_array,
    l2,
    sample_sigma2,
    sample_theta,
    sample_xi,
    set_seed,
    solve_spd,
    to_numpy,
)
from . import elbo, hsgp, kernels
from .simulate import simulate_modules
from .heldout import correlation_surfaces, ebh_qvalues, identify_scgs
from .hsgp import HSGPBasis, select_lengthscale

__version__ = "0.2.0"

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
    "update_xi",
    "cavi",
    "scr_init",
    "cov2cor",
    "simulate_data_cov",
    "simulate_modules",
    "classify_edges",
    "identify_scgs",
    "correlation_surfaces",
    "ebh_qvalues",
    "to_numpy",
    "sample_theta",
    "sample_xi",
    "sample_sigma2",
    "elbo",
    "hsgp",
    "kernels",
    "HSGPBasis",
    "select_lengthscale",
    "__version__",
]
