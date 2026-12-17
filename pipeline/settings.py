"""Fixed settings of the simulation study, saved with every file."""

import numpy as np

P = 40  # genes; 31 of them are in modules
RANK = round(3 * np.log(P))  # L = K
PRIORS = dict(a_delta=(2.1, 3.1), b_delta=1.0, a0=2.0, b0=1.0, nu=3.0)
KERNEL = "matern32"
SWEEPS = 500
ELBO_EVERY = 10  # sweeps between recorded values of the ELBO
ALPHA = 0.1  # e-BH level
LEVEL = 0.95  # intervals of sigma^2, the quantiles of its inverse gamma q

SETTINGS = dict(
    P=P,
    RANK=RANK,
    PRIORS=PRIORS,
    KERNEL=KERNEL,
    SWEEPS=SWEEPS,
    ELBO_EVERY=ELBO_EVERY,
    ALPHA=ALPHA,
    LEVEL=LEVEL,
)
