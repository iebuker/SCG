"""Step 5. The finished datasets of a study together.

    python collect.py RUNS     reads RUNS/*/summary.csv and RUNS/*/pairs.csv

Writes RUNS/summary.csv (one row per dataset) and RUNS/pairs.csv (one row per gene pair
and dataset), and prints, for each n,

    TPR = TP / (TP + FN),  FDP = FP / max(TP + FP, 1),  FPR = FP / (FP + TN),
    MCC = (TP TN - FP FN) / sqrt((TP + FP)(TP + FN)(TN + FP)(TN + FN)).

The mean of FDP over datasets estimates the false discovery rate."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["TPR", "FDP", "FPR", "MCC"]


def with_metrics(runs):
    TP, FP, FN, TN = (runs[c].astype(float) for c in ("TP", "FP", "FN", "TN"))
    root = np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    return runs.assign(
        TPR=TP / (TP + FN),
        FDP=FP / np.maximum(TP + FP, 1),
        FPR=FP / (FP + TN),
        MCC=(TP * TN - FP * FN) / np.where(root > 0, root, 1),
    )


def main(root):
    done = sorted(root.glob("*/summary.csv"))
    if not done:
        raise SystemExit(f"no finished dataset in {root}")
    unfinished = [
        d.name for d in root.iterdir() if d.is_dir() and d / "summary.csv" not in done
    ]
    runs, pairs = [], []
    for path in done:
        row = pd.read_csv(path)
        runs.append(row)
        table = pd.read_csv(path.with_name("pairs.csv"))
        table.insert(0, "seed", row["seed"][0])
        table.insert(0, "n", row["n"][0])
        pairs.append(table)
    runs = with_metrics(pd.concat(runs)).sort_values(["n", "seed"])
    pairs = pd.concat(pairs).sort_values(["n", "seed"], kind="stable")
    if runs["commit"].nunique() > 1:
        print("WARNING: the datasets come from different versions of the code")
    runs.to_csv(root / "summary.csv", index=False)
    pairs.to_csv(root / "pairs.csv", index=False)

    pd.set_option("display.width", 120, "display.max_columns", 30)
    print(
        f"{len(runs)} finished, {len(unfinished)} not: {' '.join(sorted(unfinished))}"
    )
    runs["minutes"] = runs[["seconds_fit", "seconds_calls"]].sum(axis=1) / 60
    shown = ["n", "seed", "TP", "FP", "FN", *METRICS, "ell", "ell_half1", "ell_half2"]
    print("\nEACH DATASET")
    print(runs[[*shown, "minutes"]].round(3).to_string(index=False))
    print("\nMEAN AND SD OVER DATASETS")
    print(runs.groupby("n")[METRICS].agg(["mean", "std"]).round(3).to_string())
    print("\nBY TYPE OF PAIR (share called; medians over pairs and datasets)")
    table = pairs.groupby(["n", "type"]).agg(
        called=("called", "mean"),
        log_e=("log_e", "median"),
        sd_true=("sd_true", "median"),
        sd_fit=("sd_fit", "median"),
        rmse=("rmse", "median"),
        map_corr=("map_corr", "median"),
    )
    print(table.round(3).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
