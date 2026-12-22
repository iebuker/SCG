"""Tests of the ELBO and the stopping rule."""

import numpy as np
import pytest

import scr
from scr.hsgp import _clone_init
from scr.model import ELBO_EVERY


@pytest.mark.parametrize("kernel", ["se", "matern32", "matern52"])
def test_elbo_never_decreases(data, kernel):
    """The ELBO rises between evaluations."""
    Y, S, init = data
    basis = scr.HSGPBasis(S, 0.4, kernel=kernel)
    out = scr.cavi(Y, _clone_init(init), basis, max_iter=100, tol=0)
    elbo = np.asarray(out["trace"]["elbo"])
    assert len(elbo) == 100 // ELBO_EVERY and not out["trace"]["converged"]
    assert np.all(np.isfinite(elbo))
    steps = np.diff(elbo)
    assert np.all(steps >= -1e-9 * np.abs(elbo[1:]))
    assert elbo[-1] > elbo[0]


def test_elbo_rule_stops_the_fit(data):
    """The fit stops at the first change of at most tol."""
    Y, S, init = data
    basis = scr.HSGPBasis(S, 0.4)
    out = scr.cavi(Y, _clone_init(init), basis, min_iter=30, max_iter=2000, tol=1e-4)
    trace = out["trace"]
    elbo, it = np.asarray(trace["elbo"]), np.asarray(trace["elbo_iter"])
    rel = np.abs(np.diff(elbo)) / np.abs(elbo[1:])
    assert trace["converged"] and it[-1] < 2000 and it[-1] >= 30
    assert rel[-1] <= 1e-4
    assert np.all(rel[:-1][it[1:-1] >= 30] > 1e-4)
    assert len(trace["iter"]) == it[-1]
