"""Held-out SCG identification: q-values, a signal case and a null case."""

import numpy as np
import torch

import scr
from conftest import simulate

INIT = dict(L=4, K=4, a_delta=(2.1, 3.1), b_delta=1.0, a0=2.0, b0=1.0, nu=3.0)


def _run(null):
    """The calls on gene modules, and which pairs are SCGs."""
    Y, S, truth = scr.simulate_modules(2500, p=31, seed=0, null=null)
    scr.set_seed(0)
    res = scr.identify_scgs(
        torch.as_tensor(Y, device=scr.DEVICE, dtype=scr.DTYPE),
        S,
        INIT,
        ell=0.6,
        cavi_kwargs={"max_iter": 40},
    )
    return res, truth["is_scg"]


def test_ebh_matches_definition():
    """q-values of a small example, worked out by hand."""
    e = np.array([1000.0, 30.0, 0.5, 2.0])
    np.testing.assert_allclose(scr.ebh_qvalues(np.log(e)), [0.004, 4 / 60, 1.0, 4 / 6])


def test_finds_signal_without_false_calls():
    """Some true pairs are called and no others."""
    res, truth = _run(False)
    assert truth.any()
    assert (res["scg"] & truth).any()
    assert not (res["scg"] & ~truth).any()


def test_no_calls_when_correlation_is_constant():
    """No pair is called when every curve is constant."""
    res, truth = _run(True)
    assert not truth.any()
    assert not res["scg"].any()


def test_held_out_expression_does_not_reach_the_fit():
    """Changing the expression of D0 leaves the lengthscale and both fits from D1
    unchanged, and changes the other half's."""
    Y, S, _ = scr.simulate_modules(2500, seed=0)
    first = np.random.default_rng(0).permutation(len(Y))[: len(Y) // 2]
    Y2 = Y.copy()
    Y2[first] = np.random.default_rng(1).permutation(Y2[first])
    ells, fits, cavi = [], [], scr.heldout.cavi
    for data in (Y, Y2):
        seen = []

        def record(*args, **kwargs):
            seen.append(cavi(*args, **kwargs))
            return seen[-1]

        scr.heldout.cavi = record
        try:
            scr.set_seed(0)
            res = scr.identify_scgs(
                torch.as_tensor(data, device=scr.DEVICE, dtype=scr.DTYPE),
                S,
                INIT,
                cavi_kwargs={"max_iter": 2},
                seed=0,
            )
        finally:
            scr.heldout.cavi = cavi
        ells.append([h["ell"] for h in res.attrs["halves"]])
        fits.append([f["params"]["mu_Xi"] for f in seen])
    # fits in order: half 1 and its inner fit, half 2 and its inner fit
    assert ells[0][0] == ells[1][0]
    assert torch.equal(fits[0][0], fits[1][0]) and torch.equal(fits[0][1], fits[1][1])
    assert ells[0][1] != ells[1][1] and not torch.equal(fits[0][2], fits[1][2])


def test_record_holds_what_the_test_used():
    """log_e is the average of the two recorded ratios, and the surfaces at the fitted
    spots agree with those predicted from the basis."""
    Y, S, _ = scr.simulate_modules(900, seed=0)
    Y = torch.as_tensor(Y, device=scr.DEVICE, dtype=scr.DTYPE)
    halves = []
    res = scr.identify_scgs(
        Y, S, INIT, ell=0.5, cavi_kwargs={"max_iter": 3}, record=halves
    )
    log_u = [scr.to_numpy(h["log_u"]) for h in halves]
    np.testing.assert_allclose(res["log_e"], np.logaddexp(*log_u) - np.log(2))
    for h in halves:
        spots = torch.cat([h["test"], h["train"]]).sort().values.cpu()
        assert torch.equal(spots, torch.arange(len(Y)))
        Phi = h["basis"].Phi[h["train"]]
        fitted = scr.correlation_surfaces(h["fit"]["params"])
        predicted = scr.correlation_surfaces(h["fit"]["params"], Phi, h["xi_store"])
        for a, b in zip(fitted, predicted):
            torch.testing.assert_close(a, b)


def _toy_half(seed=0):
    """A fit to half of a small dataset (n = 49 spots, p = 5 genes), with its held-out
    spots, basis and xi_store."""
    Y, S = simulate(n_side=7, p=5, seed=seed)  # 49 spots, drawn from the SCR model
    Y = torch.as_tensor(Y, device=scr.DEVICE, dtype=scr.DTYPE)
    halves = []
    scr.set_seed(seed)
    scr.identify_scgs(
        Y,
        S,
        dict(INIT, L=2, K=2),
        ell=0.5,
        basis_kwargs=dict(m=4, c=1.5),
        cavi_kwargs={"max_iter": 5},
        record=halves,
    )
    return Y, halves[0]


def _dense_sigma(params):
    """E_q[Sigma(s_i)] (n, p, p) of a fit at its own spots, element by element:
    Theta A_i Theta^T + diag_g tr(A_i Sigma_Theta_g) + diag(b / (a - 1)),
    A_i = E[Xi_i Xi_i^T] = mu_Xi_i mu_Xi_i^T + diag(sum_k var_Xi_i[:, k])."""
    q = {k: scr.to_numpy(v) for k, v in params.items() if k != "Sigma_Theta_list"}
    ST = np.stack([scr.to_numpy(m) for m in params["Sigma_Theta_list"]])
    out = []
    for mx, vx in zip(q["mu_Xi"], q["var_Xi"]):
        A = mx @ mx.T + np.diag(vx.sum(1))
        C = q["mu_Theta"] @ A @ q["mu_Theta"].T
        C += np.diag([np.trace(A @ ST[g]) for g in range(len(ST))])
        out.append(C + np.diag(q["b_sigma"] / (q["a_sigma"] - 1.0)))
    return np.array(out)


def test_recalibration_matches_dense():
    """gamma is the common slope of log y^2 on log sd^2 at the inner spots b, with one
    intercept per gene, by a dense least-squares solve, sd predicted at b by the fit to
    the inner spots a; c_g = mean_i y_ig^2 / sd_ig^(2 gamma) over the training half, sd
    from the dense posterior mean of Sigma(s_i) of the fit to it."""
    Y, half = _toy_half()
    y = scr.to_numpy(Y)
    b = half["inner_b"].cpu().numpy()
    Phi_b = half["basis"].Phi[half["inner_b"]]
    inner = half["inner_fit"]["params"]
    sd_b = scr.correlation_surfaces(inner, Phi_b, half["inner_store"])[0].numpy()
    n, p = sd_b.shape
    X = np.c_[np.kron(np.eye(p), np.ones((n, 1))), np.log(sd_b**2).T.ravel()]
    gamma = np.linalg.lstsq(X, np.log(y[b] ** 2).T.ravel(), rcond=None)[0][-1]
    np.testing.assert_allclose(float(half["gamma"]), gamma, rtol=1e-8)
    train = half["train"].cpu().numpy()
    sd = np.sqrt(np.einsum("igg->ig", _dense_sigma(half["fit"]["params"])))
    c = (y[train] ** 2 / sd ** (2 * float(half["gamma"]))).mean(0)
    np.testing.assert_allclose(scr.to_numpy(half["dispersion"]), c, rtol=1e-10)


def test_inner_split_stays_in_the_training_half():
    """The inner spots a and b partition the training half."""
    _, half = _toy_half()
    inner = torch.cat([half["inner_a"], half["inner_b"]]).sort().values
    assert torch.equal(inner, half["train"].sort().values)


def _slope(true_power, seed=0):
    """gamma for y_ig = sd_ig^true_power eps_ig, sd a positive field (n, p)."""
    rng = np.random.default_rng(seed)
    n, p = 20000, 5
    sd = np.exp(0.5 * rng.standard_normal((n, 1)) + 0.3 * rng.standard_normal((n, p)))
    y = sd**true_power * rng.standard_normal((n, p))
    t = dict(device=scr.DEVICE, dtype=scr.DTYPE)
    return float(scr.variance_slope(torch.as_tensor(y, **t), torch.as_tensor(sd, **t)))


def test_slope_is_one_for_right_variances():
    """When the predicted SDs are right, gamma is 1."""
    assert abs(_slope(1.0) - 1.0) < 0.02


def test_slope_finds_a_flat_variance_field():
    """When the true SD is the predicted SD squared, gamma is 2."""
    assert abs(_slope(2.0) - 2.0) < 0.02


def test_slope_is_zero_for_a_spurious_pattern():
    """When the predicted SDs vary but the true ones do not, gamma is 0."""
    assert abs(_slope(0.0)) < 0.02


def test_log_ratio_matches_dense():
    """log U of every pair from bivariate normal densities: the held-out z under the
    predicted correlations, against the covariance that fits z best."""
    from scipy.stats import multivariate_normal

    Y, half = _toy_half()
    test = half["test"].cpu().numpy()
    Phi = half["basis"].Phi[half["test"]]
    sd, rho = scr.correlation_surfaces(half["fit"]["params"], Phi, half["xi_store"])
    sd, rho = sd.numpy(), rho.numpy()
    c, gamma = scr.to_numpy(half["dispersion"]), float(half["gamma"])
    Z = scr.to_numpy(Y)[test] / (np.sqrt(c) * sd**gamma)
    j, k = np.triu_indices(Y.shape[1], 1)
    want = []
    for e, (a, b) in enumerate(zip(j, k)):
        z = Z[:, [a, b]]
        vary = sum(
            multivariate_normal(cov=[[1, r], [r, 1]]).logpdf(zi)
            for zi, r in zip(z, rho[:, e])
        )
        const = multivariate_normal(cov=z.T @ z / len(z)).logpdf(z).sum()
        want.append(vary - const)
    np.testing.assert_allclose(scr.to_numpy(half["log_u"]), want, rtol=1e-8)
