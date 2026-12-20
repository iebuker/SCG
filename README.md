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
linear in the number of spots. The tests check the basis against the exact GP.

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
Y, S, truth = scr.simulate_modules(5041, p=40, seed=0)

# 2. sparse-PCA warm start, with L = K = round(3 log p)
L = K = int(np.round(3 * np.log(Y.shape[1])))
init = scr.scr_init(Y, L=L, K=K, a_delta=(2.1, 3.1),
                    b_delta=1.0, a0=2.0, b0=1.0, nu=3.0)

# 3. length-scale from the data, HSGP basis, CAVI
Y_t = torch.as_tensor(Y, device=scr.DEVICE, dtype=scr.DTYPE)
sel = scr.select_lengthscale(Y_t, S, init)
fit = sel["fit"]

# 4. correlations at every spot, (n, pairs), pairs as in np.triu_indices(p, 1)
sd, rho = scr.correlation_surfaces(fit["params"])

# 5. SCGs: e-value, p-value, q-value and call for every pair
priors = dict(L=L, K=K, a_delta=(2.1, 3.1), b_delta=1.0, a0=2.0, b0=1.0, nu=3.0)
calls = scr.identify_scgs(Y_t, S, priors, alpha=0.1)

# 6. effect size: SD over spots of each pair's fitted correlation
calls["spatial_sd"] = rho.std(0).numpy()
```

The lengthscale and the basis are chosen from the data. To set them yourself:

```python
basis = scr.HSGPBasis(S, 0.5, m="auto", c=2.0)   # lengthscale 0.5, a wider box
fit = scr.cavi(Y_t, init, basis)   # stops when the ELBO settles (tol=1e-6), at most 1000 sweeps
calls = scr.identify_scgs(Y_t, S, priors, ell=0.5, basis_kwargs=dict(c=2.0))
```

`m` is the number of basis functions per axis and `c` the half-width of the box over
the half-range of the coordinates. `"auto"` gives the minimum of Riutort-Mayol et al.
(2023), with `c` at least 1.5; a smaller value gives a warning.

`scr.identify_scgs` tests each pair by held-out likelihood ratios. Before the test, the
predicted variances are recalibrated on the training half as `c_g * sd^(2 gamma)`: `gamma`
is the slope of log squared expression on log predicted variance at training spots that
an inner fit did not see, and `c_g` the scale per gene.

`scr.cavi` computes the ELBO every 10 sweeps and stops, from `min_iter` (100) on, at the
first evaluation whose relative change over those 10 sweeps is at most `tol` (1e-6), or
after `max_iter` (1000) sweeps; `tol=0` runs exactly `max_iter`. `fit["trace"]["converged"]`
says which happened.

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

