# SCG: Spatially Co-expressed Gene Identification

## Model

Observations `Y` (`n` spots × `p` genes) are modelled as

```
Y[i, :] = Theta @ Xi_i @ eta_i + epsilon_i
```

where `Theta` (`p` × `L`) are global gene loadings, `Xi_i` (`L` × `K`) are
spatially varying coefficients at spot `i` drawn from independent Gaussian
process priors, and `eta_i` (`K`,) are latent factor scores. Inference is
performed via coordinate-ascent variational inference (CAVI) under a
mean-field approximation.

The Gaussian-process priors use a Matérn 3/2 kernel (squared exponential and
Matérn 5/2 are also available) and are approximated with a Hilbert-space basis
(HSGP; Solin & Särkkä 2020; Riutort-Mayol et al. 2023), which keeps the cost
linear in the number of spots. The exact GP is kept as a reference for small
datasets.

## Installation

```bash
pip install git+https://github.com/iebuker/SCG.git
```

The code as used for the bioRxiv preprint is tagged `v0.1-preprint`:

```bash
pip install git+https://github.com/iebuker/SCG.git@v0.1-preprint
```

Requires: 

- numpy>=1.23
- scikit-learn>=1.1
- torch>=2.0
- pandas>=1.4

## Quick start

```python
import numpy as np
import torch
import scr

scr.set_seed(0)

# 1. data + spatial coordinates
Y, S, info = scr.simulate_data_cov(N=10000, p=10, seed=0)

# 2. sparse-PCA warm start, with L = K = round(3 log p)
L = K = int(np.round(3 * np.log(Y.shape[1])))
init = scr.scr_init(Y, L=L, K=K, a_delta=(2.1, 3.1),
                    b_delta=1.0, a0=2.0, b0=1.0, nu=3.0)

# 3. length-scale from the data, HSGP basis, CAVI
Y_t = torch.as_tensor(Y, device=scr.DEVICE, dtype=scr.DTYPE)
sel = scr.select_lengthscale(Y_t, S, init)
fit = sel["fit"]
```

The exact GP remains available as a reference for small datasets: pass
`scr.kernels.kernel_matrix(S, ell=sel["ell"], kernel="matern32")` (as a tensor)
to `scr.cavi` in place of `basis`.

## Simulation study

One job per simulated dataset of gene modules, on a GPU node, from `pipeline/`. The
settings are in `settings.py`.

```bash
pip install h5py
cd pipeline
sbatch run_one.sh 5041 0               # number of spots, seed
sbatch --array=1-20 run_one.sh 40000   # seeds 1 to 20
```

| step | writes to `runs/n<N>_seed<SEED>/` | contents |
|---|---|---|
| `simulate.py` | `data.h5` | expression, coordinates and the truth |
| `fit.py` | `fit.h5` | the fit to all spots: basis, starting values, variational parameters, trace, correlation surfaces |
| `identify.py` | `calls.h5` | the SCG calls and everything about the two half fits |
| `assess.py` | `pairs.csv`, `genes.csv`, `columns.csv`, `summary.csv` | comparison with the truth |
| `collect.py` | `runs/summary.csv`, `runs/pairs.csv` | all finished datasets together: `python collect.py runs` |

Each dataset in the HDF5 files names its axes in the attribute `dims`. R reads them in
reverse and counts from 1, while the stored indices count from 0:

```r
library(rhdf5)
h5ls("data.h5")
rho <- t(h5read("data.h5", "rho"))      # spot x pair
pairs <- t(h5read("data.h5", "pairs")) + 1
h5readAttributes("fit.h5", "/")         # settings, commit, time, memory
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

See https://iebuker.github.io/SCG/ for a full worked example in Python and R, along with installation instructions.

## Data availability

The repository contains the data required to reproduce our analyses of the tumor-promoting inflammation pathway in the breast cancer application. All datasets, in both their raw and preprocessed forms, have been deposited in Zenodo:

Buker, I., Ni, Y., Hicks, S., Kang, J., & Acharyya, S. (2026). *SCG: Identifying spatially co-expressed genes using spatial covariance regression* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.22061520


## Authors

Ihsan E. Buker (iebuker@uab.edu) and Satwik Acharyya (acharyya@uab.edu)

## License

MIT

## Publication 

Buker, I. E., Ni, Y., Hicks, S. C., Kang, J., & Acharyya, S. (2026). [*SCG: Identifying spatially co-expressed genes using spatial covariance regression*](https://doi.org/10.64898/2026.09.01.748618) [Preprint]. bioRxiv.

