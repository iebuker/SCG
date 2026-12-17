"""Simulate gene modules, fit SCR to all spots and identify the SCGs.

    python fit_modules.py N SEED OUT

Writes OUT/fit.npz (data, truth and variational posterior), OUT/halves.csv (ell, c
and m of the two half fits) and OUT/calls.csv (one row per gene pair).

The lengthscale is estimated from all spots for the full fit and from each training
half for the test; the other settings are the constants below."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import scr

P = 40  # genes; 31 of them are in modules
SWEEPS = 500
RANK = round(3 * np.log(P))  # L = K
PRIORS = dict(a_delta=(2.1, 3.1), b_delta=1.0, a0=2.0, b0=1.0, nu=3.0)
ALPHA = 0.1  # e-BH level


def main(N, seed, out):
    out.mkdir(parents=True, exist_ok=True)
    Y, S, truth = scr.simulate_modules(N, p=P, seed=seed)
    Y_t = torch.as_tensor(Y, device=scr.DEVICE, dtype=scr.DTYPE)
    print(f"n={len(Y)} p={P} L=K={RANK}", flush=True)

    scr.set_seed(seed)
    init = scr.scr_init(Y, L=RANK, K=RANK, device=scr.DEVICE, **PRIORS)
    store, start = {}, time.time()
    chosen = scr.select_lengthscale(
        Y_t,
        S,
        init,
        extra_m=0,
        cavi_kwargs={"max_iter": SWEEPS, "xi_store": store, "track_elbo": 10},
    )
    fit, basis = chosen["fit"], chosen["basis"]
    q = fit["params"]
    print(f"full fit: {time.time() - start:.0f} s", flush=True)

    # q(beta_rk) = N(beta[r, k], (L L^T)^{-1}), L = chol[r, k]
    slices = [[store[r, k] for k in range(RANK)] for r in range(RANK)]
    Sigma = truth["Sigma_array"]
    d = np.sqrt(np.einsum("ijj->ij", Sigma))
    j, k = truth["pairs"].T
    np.savez(
        out / "fit.npz",
        Y=Y,
        S=S,
        ell=chosen["ell"],
        ell_acf=chosen["ell_acf"],
        c=basis.c_d,
        m=basis.m_d,
        rho=(Sigma[:, j, k] / (d[:, j] * d[:, k])).astype(np.float32),
        is_scg=truth["is_scg"],
        edge_type=truth["edge_type"],
        pairs=truth["pairs"],
        module=truth["module"],
        sigma2=truth["delta_sq"],
        Phi=scr.to_numpy(basis.Phi),
        beta=np.array([[scr.to_numpy(b) for b, _ in row] for row in slices]),
        chol=np.array([[scr.to_numpy(c) for _, c in row] for row in slices]),
        mu_Theta=scr.to_numpy(q["mu_Theta"]),
        Sigma_Theta=scr.to_numpy(q["Sigma_Theta_list"]),
        mu_Xi=scr.to_numpy(q["mu_Xi"]),
        var_Xi=scr.to_numpy(q["var_Xi"]),
        a_sigma=scr.to_numpy(q["a_sigma"]),
        b_sigma=scr.to_numpy(q["b_sigma"]),
        a_delta=scr.to_numpy(q["a_delta"]),
        b_delta=scr.to_numpy(q["b_delta"]),
        elbo=fit["trace"]["elbo"],
        elbo_iter=fit["trace"]["elbo_iter"],
    )

    start = time.time()
    scr.set_seed(seed)
    calls = scr.identify_scgs(
        Y_t,
        S,
        dict(L=RANK, K=RANK, **PRIORS),
        params=q,
        cavi_kwargs={"max_iter": SWEEPS},
        alpha=ALPHA,
        seed=seed,
    )
    calls.to_csv(out / "calls.csv", index=False)
    halves = pd.DataFrame(calls.attrs["halves"])
    halves.to_csv(out / "halves.csv", index=False)
    print(halves.to_string(), flush=True)
    print(f"two half fits: {time.time() - start:.0f} s", flush=True)
    found = calls["scg"].to_numpy()
    true = truth["is_scg"]
    print(f"TP {(found & true).sum()} of {true.sum()}, FP {(found & ~true).sum()}")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
