"""Tests of the SCG calls."""

import numpy as np
import torch

import scr

INIT = dict(L=4, K=4, a_delta=(2.1, 3.1), b_delta=1.0, a0=2.0, b0=1.0, nu=3.0)


def _run(null):
    """Calls on simulated modules, and the true SCGs."""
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


def test_bh_matches_definition():
    """q-values of a small example worked out by hand."""
    p = np.array([0.01, 0.5, 0.02, 0.9])
    np.testing.assert_allclose(scr.bh_qvalues(p), [0.04, 2 / 3, 0.04, 0.9])


def test_finds_signal_without_false_calls():
    """Some true pairs are called and no others."""
    res, truth = _run(False)
    assert truth.any()
    assert (res["scg"] & truth).any()
    assert not (res["scg"] & ~truth).any()


def test_no_calls_when_correlation_is_constant():
    """No pair is called under the null."""
    res, truth = _run(True)
    assert not truth.any()
    assert not res["scg"].any()


def test_held_out_expression_does_not_reach_the_fit():
    """Held-out expression does not change the training fit."""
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
    # the first half's fit never sees the changed spots, the second one does
    assert ells[0][0] == ells[1][0] and torch.equal(fits[0][0], fits[1][0])
    assert ells[0][1] != ells[1][1] and not torch.equal(fits[0][1], fits[1][1])


def test_record_holds_what_the_test_used():
    """The record reproduces T and the fitted surfaces."""
    Y, S, _ = scr.simulate_modules(900, seed=0)
    Y = torch.as_tensor(Y, device=scr.DEVICE, dtype=scr.DTYPE)
    halves = []
    res = scr.identify_scgs(
        Y, S, INIT, ell=0.5, cavi_kwargs={"max_iter": 3}, record=halves
    )
    T = [scr.to_numpy(h["T"]) for h in halves]
    np.testing.assert_allclose(res["T"], (T[0] + T[1]) / 2)
    for h in halves:
        spots = torch.cat([h["test"], h["train"]]).sort().values.cpu()
        assert torch.equal(spots, torch.arange(len(Y)))
        Phi = h["basis"].Phi[h["train"]]
        fitted = scr.correlation_surfaces(h["fit"]["params"])
        predicted = scr.correlation_surfaces(h["fit"]["params"], Phi, h["xi_store"])
        for a, b in zip(fitted, predicted):
            torch.testing.assert_close(a, b)


def test_statistic_matches_loop():
    """T matches its definition, computed one pair at a time."""
    rng = np.random.default_rng(0)
    n, p = 40, 4
    j, k = np.triu_indices(p, 1)
    Y, sd = rng.standard_normal((n, p)), rng.uniform(0.5, 2.0, (n, p))
    rho = rng.uniform(-0.5, 0.5, (n, len(j)))
    z = Y / sd
    z /= np.sqrt((z**2).mean(0))
    want = []
    for e, (a, b) in enumerate(zip(j, k)):
        r = np.mean(z[:, a] * z[:, b])
        u = z[:, a] * z[:, b] - r * (z[:, a] ** 2 + z[:, b] ** 2) / 2
        L = (u - u.mean()) * (rho[:, e] - rho[:, e].mean())
        want.append(np.sqrt(n) * L.mean() / L.std())
    got = scr.split_statistic(*map(torch.as_tensor, (Y, sd, rho)))
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-10)


def test_statistic_is_standard_normal_when_correlation_is_constant():
    """Mean 0 and SD 1 under the null, for any predicted surface."""
    rng = np.random.default_rng(0)
    n, draws = 2000, 400
    rho = torch.as_tensor(np.sin(np.linspace(0, 6, n)))[:, None]
    T = []
    for _ in range(draws):
        Y = rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 1]], n)
        Y = torch.as_tensor(Y)
        T.append(float(scr.split_statistic(Y, torch.ones_like(Y), rho)[0]))
    assert abs(np.mean(T)) < 4 / np.sqrt(draws)
    assert abs(np.std(T) - 1) < 4 / np.sqrt(2 * draws)


def test_minimum_effect():
    """min_effect removes the pairs below it and changes nothing else."""
    Y, S, _ = scr.simulate_modules(900, seed=0)
    Y = torch.as_tensor(Y, device=scr.DEVICE, dtype=scr.DTYPE)
    kwargs = dict(ell=0.5, cavi_kwargs={"max_iter": 20}, alpha=0.5)
    scr.set_seed(0)
    all_calls = scr.identify_scgs(Y, S, INIT, min_effect=0.0, **kwargs)
    scr.set_seed(0)
    calls = scr.identify_scgs(Y, S, INIT, min_effect=0.1, **kwargs)
    np.testing.assert_allclose(calls["T"], all_calls["T"])
    np.testing.assert_allclose(calls["effect"], calls["T"] / np.sqrt(len(Y) / 2))
    assert calls["scg"].equals(all_calls["scg"] & (calls["effect"] >= 0.1))
    assert calls["scg"].sum() < all_calls["scg"].sum()
