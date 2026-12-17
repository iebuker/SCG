"""Step 4. Posterior draws, and the fit and calls against the truth.

    python assess.py OUT     reads OUT/data.h5, fit.h5 and calls.h5

Theta and Xi are identified only up to rotation, sign and scale, so the checks are on
what the data determine, rho_gh(s) and sigma_g^2. Draws of rho come from

    theta_g ~ N(mu_g, Sigma_g),  Xi[:, r, k] = Phi beta_rk,
    beta_rk ~ N(mu_beta, (C C^T)^{-1}),  sigma_g^2 ~ InvGa(a_g, b_g),
    rho = cov2cor(Theta Xi Xi^T Theta^T + diag(sigma^2)),

independent across blocks, as in q. Writes

    posterior.h5   the draws of Theta, beta and sigma^2; mean, SD and interval of
                   every rho_gh(s); draws of the SD of rho_gh(s) over spots
    pairs.csv      one row per gene pair
    genes.csv      one row per gene
    columns.csv    one row per column of Theta
    summary.csv    one row: the settings of the run, confusion counts, time, memory"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scr
import torch
from scipy.linalg import solve_triangular
from scipy.stats import invgamma
from settings import DRAWS, LEVEL, P
from storage import read_h5, start_step, step_record, write_h5

CHUNK = 250  # spots at a time
TAIL = (1 - LEVEL) / 2


def posterior_draws(q, rng):
    """DRAWS draws of Theta (D, p, L), beta (D, L, K, M) and sigma^2 (D, p)."""
    p, L = q["mu_Theta"].shape
    half = np.linalg.cholesky(q["Sigma_Theta"])
    z = rng.standard_normal((DRAWS, p, L))
    Theta = q["mu_Theta"] + np.einsum("glm,dgm->dgl", half, z)
    sigma2 = q["b_sigma"] / rng.gamma(q["a_sigma"], size=(DRAWS, p))
    _, K, M = q["mu_beta"].shape
    beta = np.empty((DRAWS, L, K, M))
    for r in range(L):
        for k in range(K):
            z = rng.standard_normal((M, DRAWS))
            dev = solve_triangular(q["chol_beta"][r, k].T, z, lower=False)
            beta[:, r, k] = q["mu_beta"][r, k] + dev.T
    return Theta, beta, sigma2


def quantile(ordered, level):
    """Linear-interpolation quantile of values sorted along the first axis."""
    at = (len(ordered) - 1) * level
    i = int(at)
    return ordered[i] + (at - i) * (ordered[min(i + 1, len(ordered) - 1)] - ordered[i])


def rho_posterior(Phi, Theta, beta, sigma2, pairs):
    """Mean, SD and interval of rho (n, E), and the draws of its SD over spots (D, E)."""
    Phi, Theta, beta, sigma2 = (
        torch.as_tensor(x, device=scr.DEVICE, dtype=scr.DTYPE)
        for x in (Phi, Theta, beta, sigma2)
    )
    j, k = torch.as_tensor(pairs.T, device=scr.DEVICE)
    n = len(Phi)
    total = torch.zeros(DRAWS, len(j), device=scr.DEVICE, dtype=scr.DTYPE)
    squares = torch.zeros_like(total)
    parts = []
    for i in range(0, n, CHUNK):
        Xi = torch.einsum("im,drkm->dirk", Phi[i : i + CHUNK], beta)
        Lambda = torch.einsum("dgr,dirk->digk", Theta, Xi)
        C = Lambda @ Lambda.transpose(2, 3)
        sd = torch.sqrt(torch.diagonal(C, dim1=2, dim2=3) + sigma2[:, None])
        rho = C[:, :, j, k] / (sd[:, :, j] * sd[:, :, k])  # (D, chunk, E)
        total += rho.sum(1)
        squares += (rho**2).sum(1)
        ordered = torch.sort(rho, dim=0).values
        summary = (
            rho.mean(0),
            rho.std(0),
            quantile(ordered, TAIL),
            quantile(ordered, 1 - TAIL),
        )
        parts.append([x.float().cpu().numpy() for x in summary])
    mean, sd, lo, hi = (np.concatenate(x) for x in zip(*parts))
    spatial_sd = torch.sqrt(torch.clamp(squares / n - (total / n) ** 2, min=0.0))
    return mean, sd, lo, hi, spatial_sd.cpu().numpy()


def pair_table(data, fit, calls, mean, lo, hi, spatial_sd):
    """Errors and coverage are over spots; map_corr is the correlation over spots of
    the posterior mean and the truth, defined only where the truth varies."""
    rho, scg = data["rho"], data["is_scg"].astype(bool)
    a, b = rho - rho.mean(0), mean - mean.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        map_corr = (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))
    return pd.DataFrame(
        {
            "gene1": data["pairs"][:, 0],
            "gene2": data["pairs"][:, 1],
            "type": data["edge_type"],
            "is_scg": scg.astype(int),
            "called": calls["scg"],
            "log_e": calls["log_e"],
            "p_value": calls["p_value"],
            "q_value": calls["q_value"],
            "log_u_1": calls["half1"]["log_u"],
            "log_u_2": calls["half2"]["log_u"],
            "sd_true": rho.std(0),
            "sd_fit": mean.std(0),
            "sd_lo": np.quantile(spatial_sd, TAIL, axis=0),
            "sd_hi": np.quantile(spatial_sd, 1 - TAIL, axis=0),
            "mean_true": rho.mean(0),
            "mean_fit": mean.mean(0),
            "bias": (mean - rho).mean(0),
            "rmse": np.sqrt(((mean - rho) ** 2).mean(0)),
            "max_error": np.abs(mean - rho).max(0),
            "map_corr": np.where(scg, map_corr, np.nan),
            "coverage": ((lo <= rho) & (rho <= hi)).mean(0),
            "width": (hi - lo).mean(0),
        }
    )


def gene_table(data, q):
    post = invgamma(q["a_sigma"], scale=q["b_sigma"])
    genes = pd.DataFrame(
        {
            "gene": np.arange(P),
            "module": data["module"],
            "sigma2_true": data["sigma2"],
            "sigma2_fit": post.mean(),
            "lo": post.ppf(TAIL),
            "hi": post.ppf(1 - TAIL),
        }
    )
    inside = genes["sigma2_true"].between(genes["lo"], genes["hi"])
    genes["covered"] = inside.astype(int)
    return genes


def column_table(q):
    """Size of column r: ||theta_.r|| times the RMS over spots of ||Xi_i[r, :]||."""
    theta = np.sqrt((q["mu_Theta"] ** 2).sum(0))
    xi = np.sqrt((q["mu_Xi"] ** 2).sum(2).mean(0))
    return pd.DataFrame(
        {
            "column": np.arange(len(theta)),
            "theta_norm": theta,
            "xi_norm": xi,
            "size": theta * xi,
            "e_tau": np.cumprod(q["a_delta"] / q["b_delta"]),
        }
    )


def summary_row(pairs, fit, calls, records):
    scg, called = pairs["is_scg"] == 1, pairs["called"] == 1
    row = dict(
        n=records["data"]["n"],
        p=P,
        seed=records["data"]["seed"],
        TP=(called & scg).sum(),
        FP=(called & ~scg).sum(),
        FN=(~called & scg).sum(),
        TN=(~called & ~scg).sum(),
        ell=fit["basis"]["ell"],
        ell_half1=calls["half1"]["basis"]["ell"],
        ell_half2=calls["half2"]["basis"]["ell"],
    )
    for step, record in records.items():
        for name in ("seconds", "cpu_gb", "gpu_gb"):
            row[f"{name}_{step}"] = record[name]
    return pd.DataFrame([dict(row, commit=records["fit"]["commit"])])


def main(out):
    (data, r1), (fit, r2), (calls, r3) = (
        read_h5(out / f"{name}.h5") for name in ("data", "fit", "calls")
    )
    if len({(r["n"], r["seed"]) for r in (r1, r2, r3)}) > 1:
        raise ValueError(f"the files in {out} are from different datasets")
    start = start_step()
    q = fit["q"]
    Theta, beta, sigma2 = posterior_draws(q, np.random.default_rng(int(r1["seed"])))
    mean, sd, lo, hi, spatial_sd = rho_posterior(
        fit["basis"]["Phi"], Theta, beta, sigma2, data["pairs"]
    )
    record = step_record(start)
    write_h5(
        out / "posterior.h5",
        dict(
            Theta=Theta,
            beta=beta.astype(np.float32),
            sigma2_draws=sigma2,
            spatial_sd=spatial_sd,
            rho_mean=mean,
            rho_sd=sd,
            rho_lo=lo,
            rho_hi=hi,
        ),
        n=r1["n"],
        seed=r1["seed"],
        **record,
    )
    pairs = pair_table(data, fit, calls, mean, lo, hi, spatial_sd)
    genes, columns = gene_table(data, q), column_table(q)
    records = dict(data=r1, fit=r2, calls=r3, posterior=record)
    summary = summary_row(pairs, fit, calls, records)
    pairs.to_csv(out / "pairs.csv", index=False)
    genes.to_csv(out / "genes.csv", index=False)
    columns.to_csv(out / "columns.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)

    pd.set_option("display.width", 120, "display.max_columns", 30)
    print("\nSELECTION AND ESTIMATION (medians over pairs; coverage is a mean)")
    table = pairs.groupby("type").agg(
        pairs=("called", "size"),
        called=("called", "sum"),
        log_e=("log_e", "median"),
        sd_true=("sd_true", "median"),
        sd_fit=("sd_fit", "median"),
        rmse=("rmse", "median"),
        map_corr=("map_corr", "median"),
        coverage=("coverage", "mean"),
        width=("width", "median"),
    )
    print(table.round(3))
    print(f"\nNOISE VARIANCES: {genes['covered'].sum()} of {P} intervals cover")
    print("\nCOLUMNS OF THETA\n", columns.round(3).to_string(index=False))
    print("\nSUMMARY\n", summary.T.to_string(header=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
