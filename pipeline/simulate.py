"""Step 1. One dataset of gene modules and its truth.

    python simulate.py N SEED OUT     writes OUT/data.h5

Sigma(s_i) = (W * g_i)(W * g_i)^T + diag(sigma2); sd and rho are its SDs and
correlations at every spot."""

import sys
from pathlib import Path

import numpy as np
from settings import P
from storage import start_step, step_record, write_h5

import scr


def main(N, seed, out):
    out.mkdir(parents=True, exist_ok=True)
    start = start_step()
    Y, S, truth = scr.simulate_modules(N, p=P, seed=seed)
    Sigma = truth["Sigma_array"]
    sd = np.sqrt(np.einsum("ijj->ij", Sigma))
    j, k = truth["pairs"].T
    write_h5(
        out / "data.h5",
        dict(
            Y=Y,
            S=S,
            pairs=truth["pairs"],
            is_scg=truth["is_scg"],
            edge_type=truth["edge_type"],
            module=truth["module"],
            W=truth["W"],
            g=truth["g"],
            sigma2=truth["delta_sq"],
            sd=sd,
            rho=(Sigma[:, j, k] / (sd[:, j] * sd[:, k])).astype(np.float32),
        ),
        n=len(Y),
        seed=seed,
        **step_record(start),
    )
    print(f"data.h5: n={len(Y)} p={P} seed={seed}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
