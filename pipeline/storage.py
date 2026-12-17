"""HDF5 files of the study. Nested dicts become groups. Every dataset carries its axes
in the attribute "dims", and every file the settings, code version, time and memory of
the step that wrote it.

R (rhdf5, hdf5r) and MATLAB read the axes in reverse: (spot, gene) becomes
(gene, spot). Indices of spots, genes and pairs count from 0."""

import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from settings import SETTINGS

import scr

# Axes by dataset name. spot: n, gene: p, pair: p (p - 1) / 2, l: rows of Xi (columns
# of Theta), k: factors, basis: HSGP functions, axis: the two coordinates.
DIMS = {
    "Y": "spot, gene",
    "S": "spot, axis",
    "pairs": "pair, end",
    "is_scg": "pair",
    "edge_type": "pair",
    "module": "gene",
    "W": "gene, curve",
    "g": "spot, curve",
    "sigma2": "gene",
    "sd": "spot, gene",
    "rho": "spot, pair",
    "Phi": "spot, basis",
    "prior_var": "basis",
    "c": "axis",
    "m": "axis",
    "mu_Theta": "gene, l",
    "Sigma_Theta": "gene, l, l",
    "mu_eta": "spot, k",
    "Sigma_eta": "spot, k, k",
    "mu_Xi": "spot, l, k",
    "var_Xi": "spot, l, k",
    "mu_beta": "l, k, basis",
    "chol_beta": "l, k, basis, basis",
    "a_phi": "gene, l",
    "b_phi": "gene, l",
    "a_delta": "l",
    "b_delta": "l",
    "a_sigma": "gene",
    "b_sigma": "gene",
    "prior_prec": "k, k",
    "test": "held-out spot",
    "train": "training spot",
    "sd_test": "held-out spot, gene",
    "rho_test": "held-out spot, pair",
    "log_u": "pair",
    "log_e": "pair",
    "p_value": "pair",
    "q_value": "pair",
    "scg": "pair",
    "Theta": "draw, gene, l",
    "beta": "draw, l, k, basis",
    "sigma2_draws": "draw, gene",
    "spatial_sd": "draw, pair",
    "rho_mean": "spot, pair",
    "rho_sd": "spot, pair",
    "rho_lo": "spot, pair",
    "rho_hi": "spot, pair",
}


def to_array(x):
    """An array HDF5 can hold: tensors and lists of them stacked, booleans as 0/1 and
    integers of 32 bits, which R reads as its own."""
    x = np.asarray(scr.to_numpy(x))
    if x.dtype.kind in "bi":
        return x.astype(np.int32)
    return x.astype(h5py.string_dtype()) if x.dtype.kind == "U" else x


def write_group(group, arrays):
    for name, value in arrays.items():
        if value is None:
            continue
        if isinstance(value, dict):
            write_group(group.create_group(name), value)
            continue
        x = to_array(value)
        big = x.dtype.kind == "f" and x.nbytes > 2**20
        packed = dict(compression="gzip", compression_opts=1, shuffle=True)
        data = group.create_dataset(name, data=x, **(packed if big else {}))
        if name in DIMS:
            if x.ndim != len(DIMS[name].split(",")):
                raise ValueError(f"{name} has shape {x.shape}, not ({DIMS[name]})")
            data.attrs["dims"] = DIMS[name]


def start_step():
    """The clock, with the GPU memory counter reset."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return time.time()


def step_record(start):
    """Time, peak memory and versions of a step. cpu_gb is the peak of the process."""
    repo = Path(__file__).resolve().parent.parent
    git = [
        subprocess.run(a, cwd=repo, capture_output=True, text=True).stdout.strip()
        for a in (
            ["git", "rev-parse", "HEAD"],
            ["git", "status", "--porcelain", "-uno"],
        )
    ]
    gpu = torch.cuda.is_available()
    return dict(
        seconds=time.time() - start,
        cpu_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        gpu_gb=torch.cuda.max_memory_allocated() / 2**30 if gpu else 0.0,
        gpu=torch.cuda.get_device_name() if gpu else "none",
        commit=git[0],
        uncommitted_changes=int(bool(git[1])),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        host=platform.node(),
        slurm_job=os.environ.get("SLURM_JOB_ID", "none"),
        finished=time.strftime("%Y-%m-%d %H:%M:%S"),
    )


def write_h5(path, arrays, **attrs):
    """Written under another name and renamed, so a file that exists is complete."""
    partial = path.with_suffix(".partial")
    with h5py.File(partial, "w") as f:
        f.attrs["settings"] = json.dumps(SETTINGS)
        f.attrs.update(attrs)
        write_group(f, arrays)
    partial.rename(path)


def read_group(group):
    out = {}
    for name, x in group.items():
        if isinstance(x, h5py.Group):
            out[name] = read_group(x)
        else:
            out[name] = x.asstr()[()] if h5py.check_string_dtype(x.dtype) else x[()]
    return out


def read_h5(path):
    """Arrays and attributes; a file written under other settings is an error."""
    with h5py.File(path, "r") as f:
        attrs = dict(f.attrs)
        if attrs["settings"] != json.dumps(SETTINGS):
            raise ValueError(f"{path} was written under other settings")
        return read_group(f), attrs


def stacked(xi_store, L, K):
    """q(beta_rk) = N(mu_beta[r, k], (C C^T)^{-1}), C = chol_beta[r, k]."""
    cells = [[xi_store[r, k] for k in range(K)] for r in range(L)]
    return dict(
        mu_beta=np.array([[scr.to_numpy(b) for b, _ in row] for row in cells]),
        chol_beta=np.array([[scr.to_numpy(c) for _, c in row] for row in cells]),
    )


def parameters(state):
    """The variational parameters of scr.cavi or scr.scr_init, covariances stacked."""
    return {name.replace("_list", ""): value for name, value in state.items()}


def basis_arrays(basis, ell_acf, acf):
    """The basis at all spots and how its lengthscale was chosen: lag_corr is the
    correlation by lag, lag_fitted the kernel fitted to it."""
    names = dict(lags="lag_distance", rho="lag_corr", fitted="lag_fitted")
    names.update(lags_all="lag_distance_all", rho_all_lags="lag_corr_all")
    return dict(
        ell=basis.ell,
        ell_acf=ell_acf,
        c=basis.c_d,
        m=basis.m_d,
        Phi=basis.Phi,
        prior_var=basis.prior_var,
        acf={names.get(name, name): value for name, value in acf.items()},
    )
