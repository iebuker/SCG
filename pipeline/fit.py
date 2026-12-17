"""Step 2. The fit to all spots, for estimation.

    python fit.py OUT     reads OUT/data.h5, writes OUT/fit.h5

Groups: basis, start (the initial state), q (the variational parameters), trace, and
surfaces (SDs and correlations of the posterior mean of Sigma(s))."""

import sys
from pathlib import Path

import numpy as np
import scr
import torch
from settings import ELBO_EVERY, KERNEL, PRIORS, RANK, SWEEPS
from storage import (
    basis_arrays,
    parameters,
    read_h5,
    stacked,
    start_step,
    step_record,
    write_h5,
)


def main(out):
    data, attrs = read_h5(out / "data.h5")
    n, seed = int(attrs["n"]), int(attrs["seed"])
    start = start_step()
    Y = torch.as_tensor(data["Y"], device=scr.DEVICE, dtype=scr.DTYPE)
    scr.set_seed(seed)
    init = scr.scr_init(data["Y"], L=RANK, K=RANK, device=scr.DEVICE, **PRIORS)
    xi_store = {}
    chosen = scr.select_lengthscale(
        Y,
        data["S"],
        init,
        kernel=KERNEL,
        extra_m=0,
        cavi_kwargs=dict(max_iter=SWEEPS, xi_store=xi_store, track_elbo=ELBO_EVERY),
    )
    q = chosen["fit"]["params"]
    sd, rho = scr.correlation_surfaces(q)
    record = step_record(start)
    write_h5(
        out / "fit.h5",
        dict(
            basis=basis_arrays(chosen["basis"], chosen["ell_acf"], chosen["acf"]),
            start=parameters(init),
            q={**parameters(q), **stacked(xi_store, RANK, RANK)},
            trace=chosen["fit"]["trace"],
            surfaces=dict(sd=sd, rho=rho.numpy().astype(np.float32)),
        ),
        n=n,
        seed=seed,
        **record,
    )
    print(
        f"fit.h5: {record['seconds']:.0f} s, GPU {record['gpu_gb']:.1f} GB", flush=True
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
