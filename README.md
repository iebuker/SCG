# SCG

Identify spatially co-expressed genes (SCGs): gene pairs whose correlation varies over a
tissue.

## Model

```
Y[i, :] = Theta @ Xi_i @ eta_i + eps_i
```

- `Y`: expression, `n` spots x `p` genes, normalized
- `Theta`: gene loadings, `p` x `L`
- `Xi_i`: spatial coefficients at spot `i`, `L` x `K`, with Gaussian process priors
- `eta_i`: latent factors, `K`
- `eps_i`: gene-specific noise

The model is fitted by variational inference with a Hilbert-space approximation of the
Gaussian processes.

## Installation

Requires Python 3.10 or later. A GPU is optional.

```bash
pip install git+https://github.com/iebuker/SCG.git
```

The version used for the preprint is tagged `v0.1-preprint`.

## Usage

```python
import numpy as np
import torch
import scr

scr.set_seed(0)

# data: Y (n, p) and coordinates S (n, 2)
Y, S, truth = scr.simulate_modules(5041, p=40, seed=0)
Y_t = torch.as_tensor(Y, device=scr.DEVICE, dtype=scr.DTYPE)

# fit
L = K = int(np.round(3 * np.log(Y.shape[1])))
priors = dict(L=L, K=K, a_delta=(2.1, 3.1), b_delta=1.0, a0=2.0, b0=1.0, nu=3.0)
init = scr.scr_init(Y, **priors)
fit = scr.select_lengthscale(Y_t, S, init)["fit"]

# SDs (n, p) and correlations (n, pairs) at every spot
sd, rho = scr.correlation_surfaces(fit["params"])

# SCGs at FDR 0.1 with an effect of at least 0.05
calls = scr.identify_scgs(Y_t, S, priors, alpha=0.1, min_effect=0.05)
calls["spatial_sd"] = rho.std(0).numpy()
```

`calls` has one row per gene pair with `T`, `effect`, `p_value`, `q_value` and `scg`.

- The model is fitted to a random half of the spots, and `T` measures how well the predicted
  correlations follow the products of the two genes in the other half. The halves are then
  swapped and the two values averaged.
- `T` is approximately standard normal or less spread if the correlation is constant, which
  gives `p_value` and the Benjamini-Hochberg `q_value`.
- `effect` is `T / sqrt(n / 2)`, which does not grow with the number of spots.
- `scg` is true if `q_value <= alpha` and `effect >= min_effect`. Use `min_effect=0` for the
  test alone.

To set the lengthscale yourself:

```python
basis = scr.HSGPBasis(S, 0.5)
fit = scr.cavi(Y_t, init, basis)
calls = scr.identify_scgs(Y_t, S, priors, ell=0.5)
```

A worked example in Python and R is at https://iebuker.github.io/SCG/.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Data

`data/` holds the breast cancer example (tumor-promoting inflammation pathway). All
datasets are on Zenodo: https://doi.org/10.5281/zenodo.22061520

## Citation

Buker, I. E., Ni, Y., Hicks, S. C., Kang, J., & Acharyya, S. (2026). *SCG: Identifying
spatially co-expressed genes using spatial covariance regression*. bioRxiv.
https://doi.org/10.64898/2026.09.01.748618

## Contact

Ihsan E. Buker (iebuker@uab.edu) and Satwik Acharyya (acharyya@uab.edu)

## License

MIT
