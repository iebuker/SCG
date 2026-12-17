"""Every exact CAVI sweep should not decrease the ELBO."""

import numpy as np
import pytest

import scr
from scr.hsgp import _clone_init


@pytest.mark.parametrize("kernel", ["se", "matern32", "matern52"])
def test_elbo_never_decreases(data, kernel):
    """40 sweeps, each raising the ELBO up to rounding, for every kernel."""
    Y, S, init = data
    basis = scr.HSGPBasis(S, 0.4, kernel=kernel)
    out = scr.cavi(
        Y,
        None,
        _clone_init(init),
        max_iter=40,
        min_iter=40,
        verbose=False,
        basis=basis,
        track_elbo=True,
    )
    elbo = np.asarray(out["trace"]["elbo"])
    assert len(elbo) == 40
    assert np.all(np.isfinite(elbo))
    steps = np.diff(elbo)
    assert np.all(steps >= -1e-9 * np.abs(elbo[1:]))
    assert elbo[-1] > elbo[0]
