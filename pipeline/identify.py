"""Step 3. The SCG calls, from two half fits tested on each other's spots.

    python identify.py OUT     reads OUT/data.h5, writes OUT/calls.h5

log_e, p_value, q_value and scg are the calls. Groups half1 and half2 hold the spots,
basis, q, trace and log_u of each half fit, and its predicted SDs and correlations at
the held-out spots (surfaces): log_e = log((exp log_u_1 + exp log_u_2) / 2). The spot
axis of a half's q follows its train, that of its surfaces its test."""

import sys
from pathlib import Path

import numpy as np
import scr
import torch
from settings import ALPHA, ELBO_EVERY, KERNEL, PRIORS, RANK, SWEEPS
from storage import (
    basis_arrays,
    parameters,
    read_h5,
    stacked,
    start_step,
    step_record,
    write_h5,
)


def half_arrays(half):
    q, basis = half["fit"]["params"], half["basis"]
    sd, rho = scr.correlation_surfaces(q, basis.Phi[half["test"]], half["xi_store"])
    return dict(
        test=half["test"],
        train=half["train"],
        log_u=half["log_u"],
        basis=basis_arrays(basis, half["ell_acf"], half["acf"]),
        q={**parameters(q), **stacked(half["xi_store"], RANK, RANK)},
        trace=half["fit"]["trace"],
        surfaces=dict(sd_test=sd, rho_test=rho.numpy().astype(np.float32)),
    )


def main(out):
    data, attrs = read_h5(out / "data.h5")
    n, seed = int(attrs["n"]), int(attrs["seed"])
    start = start_step()
    scr.set_seed(seed)
    halves = []
    calls = scr.identify_scgs(
        torch.as_tensor(data["Y"], device=scr.DEVICE, dtype=scr.DTYPE),
        data["S"],
        dict(L=RANK, K=RANK, **PRIORS),
        kernel=KERNEL,
        cavi_kwargs=dict(max_iter=SWEEPS, track_elbo=ELBO_EVERY),
        alpha=ALPHA,
        seed=seed,
        record=halves,
    )
    record = step_record(start)
    arrays = {c: calls[c].to_numpy() for c in ("log_e", "p_value", "q_value", "scg")}
    for i, half in enumerate(halves, 1):
        arrays[f"half{i}"] = half_arrays(half)
    write_h5(out / "calls.h5", arrays, n=n, seed=seed, **record)
    ells = [round(half["basis"].ell, 3) for half in halves]
    print(f"calls.h5: {record['seconds']:.0f} s, ell of the halves {ells}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
