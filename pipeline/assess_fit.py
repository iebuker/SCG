"""Selection, estimation and posterior intervals of one fit, against the truth.

    python assess_fit.py OUT

Reads the files of fit_modules.py. Writes OUT/pairs.csv (one row per gene pair),
OUT/genes.csv (one row per gene) and OUT/rho_posterior.npz (posterior mean and 95%
interval of every correlation on a grid of about 25 x 25 of the spots).

Theta and Xi are identified only up to rotation, sign and scale, so the checks are
on what the data determine: rho_gh(s) and sigma_g^2. Draws of rho come from

    theta_g ~ N(mu_g, Sigma_g),  Xi[:, r, k] = Phi (E[beta_rk] + L_rk^{-T} z),
    sigma_g^2 ~ InvGa(a_g, b_g),  rho = cov2cor(Theta Xi Xi^T Theta^T + diag(sigma^2)),

independent across blocks, as in q."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.stats import invgamma

DRAWS = 400
LEVEL = 0.95
SIDE = 25  # the posterior of rho is kept on about SIDE x SIDE spots


def draw_rho(f, spots, rng):
    """DRAWS draws of every correlation at the spots, (DRAWS, len(spots), E)."""
    p, L = f["mu_Theta"].shape
    K = f["mu_Xi"].shape[2]
    Phi = f["Phi"][spots]
    Xi = np.empty((DRAWS, len(spots), L, K))
    for r in range(L):
        for k in range(K):
            z = rng.standard_normal((Phi.shape[1], DRAWS))
            dev = solve_triangular(f["chol"][r, k].T, z, lower=False)
            Xi[:, :, r, k] = (Phi @ (f["beta"][r, k][:, None] + dev)).T
    half = np.linalg.cholesky(f["Sigma_Theta"])
    j, k = f["pairs"].T
    rho = np.empty((DRAWS, len(spots), len(j)), dtype=np.float32)
    for s in range(DRAWS):
        Theta = f["mu_Theta"] + np.einsum(
            "glm,gm->gl", half, rng.standard_normal((p, L))
        )
        sigma2 = f["b_sigma"] / rng.gamma(f["a_sigma"])
        Lambda = Theta @ Xi[s]  # (spots, p, K)
        C = Lambda @ Lambda.transpose(0, 2, 1)
        sd = np.sqrt(np.einsum("ijj->ij", C) + sigma2)
        rho[s] = C[:, j, k] / (sd[:, j] * sd[:, k])
    return rho


def main(out):
    f = dict(np.load(out / "fit.npz"))
    calls = pd.read_csv(out / "calls.csv")
    side = int(np.sqrt(len(f["S"])))
    step = max(1, side // SIDE)
    spots = np.arange(side**2).reshape(side, side)[::step, ::step].ravel()
    tail = (1 - LEVEL) / 2

    draws = draw_rho(f, spots, np.random.default_rng(1))
    mean = draws.mean(0)
    lo, hi = np.empty_like(mean), np.empty_like(mean)
    for e in range(0, mean.shape[1], 60):
        lo[:, e : e + 60], hi[:, e : e + 60] = np.quantile(
            draws[:, :, e : e + 60], [tail, 1 - tail], axis=0
        )
    rho = f["rho"][spots]
    np.savez(out / "rho_posterior.npz", mean=mean, lo=lo, hi=hi, rho=rho, spots=spots)

    scg = f["is_scg"]
    varies = np.where(scg, 1.0, np.nan)
    a, b = rho - rho.mean(0), mean - mean.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        map_corr = (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0)) * varies
    pairs = pd.DataFrame(
        {
            "gene1": calls["gene1"],
            "gene2": calls["gene2"],
            "type": f["edge_type"],
            "is_scg": scg,
            "called": calls["scg"],
            "log_e": calls["log_e"],
            "q_value": calls["q_value"],
            "sd_true": rho.std(0),
            "sd_fit": mean.std(0),
            "mean_true": rho.mean(0),
            "mean_fit": mean.mean(0),
            "rmse": np.sqrt(((mean - rho) ** 2).mean(0)),
            "map_corr": map_corr,
            "coverage": ((lo <= rho) & (rho <= hi)).mean(0),
            "width": (hi - lo).mean(0),
        }
    )
    pairs.to_csv(out / "pairs.csv", index=False)

    q = invgamma(f["a_sigma"], scale=f["b_sigma"])
    genes = pd.DataFrame(
        {
            "gene": np.arange(len(f["sigma2"])),
            "module": f["module"],
            "sigma2_true": f["sigma2"],
            "sigma2_fit": q.mean(),
            "lo": q.ppf(tail),
            "hi": q.ppf(1 - tail),
        }
    )
    genes["covered"] = genes["sigma2_true"].between(genes["lo"], genes["hi"])
    genes.to_csv(out / "genes.csv", index=False)

    pd.set_option("display.width", 160, "display.max_columns", 30)
    called = pairs["called"]
    print("SELECTION")
    print(f"TP {(called & scg).sum()}  FN {(~called & scg).sum()}", end="  ")
    print(f"FP {(called & ~scg).sum()}  TN {(~called & ~scg).sum()}")
    by = pairs.groupby("type")
    print(
        by.agg(
            pairs=("called", "size"),
            called=("called", "sum"),
            log_e_min=("log_e", "min"),
            log_e_median=("log_e", "median"),
            log_e_max=("log_e", "max"),
            sd_true=("sd_true", "median"),
            sd_fit=("sd_fit", "median"),
        ).round(3)
    )
    print("\nESTIMATION AND 95% INTERVALS (medians over pairs; coverage is a mean)")
    print(
        by.agg(
            rmse=("rmse", "median"),
            map_corr=("map_corr", "median"),
            map_corr_min=("map_corr", "min"),
            coverage=("coverage", "mean"),
            width=("width", "median"),
        ).round(3)
    )
    v = pairs[pairs["is_scg"]]
    print(
        "SD fit / SD true, SCGs:",
        (v["sd_fit"] / v["sd_true"]).describe().round(3).to_dict(),
    )
    print("\nMISSED SCGs")
    cols = [
        "gene1",
        "gene2",
        "type",
        "log_e",
        "q_value",
        "sd_true",
        "sd_fit",
        "map_corr",
    ]
    print(pairs.loc[scg & ~called, cols].round(3).to_string())
    print("\nNOISE VARIANCES")
    ratio = genes["sigma2_fit"] / genes["sigma2_true"]
    print(f"covered {genes['covered'].sum()} of {len(genes)}", end="  ")
    print(f"corr {np.corrcoef(genes['sigma2_fit'], genes['sigma2_true'])[0, 1]:.3f}")
    print(ratio.groupby(genes["module"]).describe().round(3))

    # size of each column: root mean over spots of ||theta_.r||^2 ||Xi_i,r.||^2
    size = np.sqrt((f["mu_Theta"] ** 2).sum(0) * (f["mu_Xi"] ** 2).sum(2).mean(0))
    print("\nCOLUMNS OF THETA: size, E[tau_r]")
    print(size.round(3), np.cumprod(f["a_delta"] / f["b_delta"]).round(2))
    elbo = f["elbo"]
    at = np.linspace(0, len(elbo) - 1, 6).astype(int)
    print("\nELBO at sweeps", f["elbo_iter"][at], elbo[at].round(0))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
