"""Held-out SCG identification: q-values, a signal case and a null case."""

import numpy as np
import torch

import scr

INIT = dict(L=4, K=4, a_delta=(2.1, 3.1), b_delta=1.0, a0=2.0, b0=1.0, nu=3.0)


def _run(frac, seed):
    """The calls on the preprint's simulation, and which correlations vary."""
    Y, S, info = scr.simulate_data_cov(
        N=1600, p=10, seed=seed, frac_genes_spatial=frac, frac_genes_const=1 - frac
    )
    scr.set_seed(0)
    res = scr.identify_scgs(
        torch.as_tensor(Y, device=scr.DEVICE, dtype=scr.DTYPE),
        S,
        INIT,
        ell=0.6,
        cavi_kwargs={"max_iter": 40},
    )
    R = np.array([scr.cov2cor(C) for C in info["Sigma_array"]])
    g, h = np.triu_indices(10, 1)
    return res, R[:, g, h].std(0) > 1e-6


def test_ebh_matches_definition():
    """q-values of a small example, worked out by hand."""
    e = np.array([1000.0, 30.0, 0.5, 2.0])
    np.testing.assert_allclose(scr.ebh_qvalues(np.log(e)), [0.004, 4 / 60, 1.0, 4 / 6])


def test_finds_signal_without_false_calls():
    """Some true pairs are called and no others."""
    res, truth = _run(0.4, 0)
    assert truth.any()
    assert (res["scg"] & truth).any()
    assert not (res["scg"] & ~truth).any()


def test_no_calls_when_correlation_is_constant():
    """No pair is called when no gene loads on a spatial curve."""
    res, truth = _run(0.0, 1)
    assert not truth.any()
    assert not res["scg"].any()


def test_held_out_expression_does_not_reach_the_fit():
    """Changing the expression of D0 leaves the lengthscale and fit from D1 unchanged,
    and changes the other half's."""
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
    assert ells[0][0] == ells[1][0] and torch.equal(fits[0][0], fits[1][0])
    assert ells[0][1] != ells[1][1] and not torch.equal(fits[0][1], fits[1][1])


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
