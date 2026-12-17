"""The module simulation's truth, checked against its true covariances."""

import collections

import numpy as np
import pytest

import scr

COUNTS = {
    "switch and sign": 32,
    "switch": 24,
    "sign reversal": 16,
    "always on": 12,
    "constant": 21,
    "zero": 675,
}


def _rho(info):
    """True correlations (n, E)."""
    Sigma = info["Sigma_array"]
    d = np.sqrt(np.einsum("ijj->ij", Sigma))
    j, k = info["pairs"].T
    return Sigma[:, j, k] / (d[:, j] * d[:, k])


@pytest.mark.parametrize("variance_log_sd", [0.0, 0.4])
def test_truth_matches_the_covariances(variance_log_sd):
    """A pair is an SCG exactly when its true correlation varies over the spots."""
    for seed in range(20):
        _, _, info = scr.simulate_modules(
            400, seed=seed, variance_log_sd=variance_log_sd
        )
        assert collections.Counter(info["edge_type"].tolist()) == COUNTS
        rho, scg, kind = _rho(info), info["is_scg"], info["edge_type"]
        assert scg.sum() == 84
        assert np.ptp(rho[:, ~scg], axis=0).max() < 1e-12
        assert np.all(rho[:, kind == "zero"] == 0)
        assert np.abs(rho[:, kind == "constant"]).min() > 0.1
        assert rho[:, scg].std(0).min() > 0.03  # every SCG clearly varies
        changes = (rho.min(0) < 0) & (rho.max(0) > 0)
        off = (rho == 0).any(0)
        assert changes[np.isin(kind, ["switch and sign", "sign reversal"])].all()
        assert not changes[np.isin(kind, ["switch", "always on", "constant"])].any()
        assert off[np.isin(kind, ["switch and sign", "switch"])].all()
        assert not off[np.isin(kind, ["always on", "constant"])].any()


def test_null_has_no_scgs():
    """null=True leaves every correlation constant."""
    _, _, info = scr.simulate_modules(400, seed=1, null=True, variance_log_sd=0.4)
    assert not info["is_scg"].any()
    assert (info["edge_type"] == "constant").sum() == 105
    assert np.ptp(_rho(info), axis=0).max() < 1e-12


def test_data_follow_the_covariances():
    """Whitened by the true covariances, the data are standard normal."""
    Y, _, info = scr.simulate_modules(20000, seed=2, variance_log_sd=0.4)
    z = np.linalg.solve(np.linalg.cholesky(info["Sigma_array"]), Y[..., None])[..., 0]
    assert np.abs(z.T @ z / len(z) - np.eye(40)).max() < 0.05
    Y2, _, _ = scr.simulate_modules(20000, seed=2, variance_log_sd=0.4)
    assert np.array_equal(Y, Y2)
