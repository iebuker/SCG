"""The vectorised starting Xi and noise variances against the spot-by-spot loop."""

import numpy as np
from reference import xi_sigma_start as xi_sigma_start_dense

from scr.model import xi_sigma_start


def test_start_matches_spot_by_spot_loop():
    rng = np.random.default_rng(0)
    n, p, L, K = 40, 5, 3, 2
    Y = rng.standard_normal((n, p))
    Theta = rng.standard_normal((p, L))
    eta = rng.standard_normal((n, K))
    eta[3] = 0.0  # a spot whose Xi stays at 0
    for got, want in zip(
        xi_sigma_start(Y, Theta, eta), xi_sigma_start_dense(Y, Theta, eta)
    ):
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)
