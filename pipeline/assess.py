"""Step 4. The fit and the calls against the truth.

    python assess.py OUT     reads OUT/data.h5, fit.h5 and calls.h5

Theta and Xi are identified only up to rotation, sign and scale, so the checks are on
what the data determine: rho_gh(s), fitted by the correlations of the posterior mean
of Sigma(s), E_q[Sigma(s)] in closed form, and sigma_g^2. Writes

    pairs.csv      one row per gene pair
    genes.csv      one row per gene
    columns.csv    one row per column of Theta
    summary.csv    one row: the dataset, confusion counts, time and memory"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import invgamma
from settings import LEVEL, P
from storage import read_h5

TAIL = (1 - LEVEL) / 2


def pair_table(data, fit, calls):
    """Errors are over spots; map_corr is the correlation over spots of the fitted and
    the true rho, defined only where the truth varies."""
    scg = data["is_scg"].astype(bool)
    rho = data["rho"].astype(float)
    fitted = fit["surfaces"]["rho"].astype(float)
    a, b = rho - rho.mean(0), fitted - fitted.mean(0)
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
            "sd_fit": fitted.std(0),
            "mean_true": rho.mean(0),
            "mean_fit": fitted.mean(0),
            "bias": (fitted - rho).mean(0),
            "rmse": np.sqrt(((fitted - rho) ** 2).mean(0)),
            "max_error": np.abs(fitted - rho).max(0),
            "map_corr": np.where(scg, map_corr, np.nan),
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
    pairs = pair_table(data, fit, calls)
    genes, columns = gene_table(data, fit["q"]), column_table(fit["q"])
    records = dict(data=r1, fit=r2, calls=r3)
    summary = summary_row(pairs, fit, calls, records)
    pairs.to_csv(out / "pairs.csv", index=False)
    genes.to_csv(out / "genes.csv", index=False)
    columns.to_csv(out / "columns.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)

    pd.set_option("display.width", 120, "display.max_columns", 30)
    print("\nSELECTION AND ESTIMATION (medians over pairs)")
    table = pairs.groupby("type").agg(
        pairs=("called", "size"),
        called=("called", "sum"),
        log_e=("log_e", "median"),
        sd_true=("sd_true", "median"),
        sd_fit=("sd_fit", "median"),
        rmse=("rmse", "median"),
        map_corr=("map_corr", "median"),
    )
    print(table.round(3))
    print(f"\nNOISE VARIANCES: {genes['covered'].sum()} of {P} intervals cover")
    print("\nCOLUMNS OF THETA\n", columns.round(3).to_string(index=False))
    print("\nSUMMARY\n", summary.T.to_string(header=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
