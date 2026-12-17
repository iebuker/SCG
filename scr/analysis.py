"""The preprint's simulation. New work uses scr.simulate_modules; the preprint's edge
rule is in the tag v0.1-preprint."""

import numpy as np

__all__ = [
    "cov2cor",
    "simulate_data_cov",
]


def cov2cor(Sigma):
    """R_jk = Sigma_jk / sqrt(Sigma_jj Sigma_kk), (p, p)."""
    Sigma = np.asarray(Sigma, dtype=float)
    d = np.sqrt(np.diag(Sigma))
    d[d <= 0] = np.inf
    R = Sigma.copy()
    R /= d[np.newaxis, :]
    R /= d[:, np.newaxis]
    R = np.clip(R, -1.0, 1.0)
    return R


def simulate_data_cov(
    N,
    p,
    K_spatial=3,
    K_const=1,
    frac_genes_spatial=0.3,
    frac_genes_const=0.7,
    noise_var=0.05,
    grid_eps=1e-8,
    seed=None,
    save_rng_state=True,
):
    """The preprint's simulation on a ceil(sqrt(N))^2 grid over [-1, 1]^2:

        Y_i ~ N(0, Lambda_i Lambda_i^T + noise_var I),  Lambda_i = Theta * B(s_i).

    B has K_spatial curves drawn from 100 fixed functions and standardized, then
    K_const constants. A share frac_genes_spatial of the genes loads N(0, 1) on
    some spatial curves and a share frac_genes_const loads N(0, 0.1^2) on the
    constants. Returns Y (n, p), S (n, 2) and a record with the seed, noise_var
    and the true covariances Sigma_array (n, p, p)."""
    if seed is None:
        seed = int(np.random.SeedSequence().entropy)
    rng = np.random.default_rng(seed)

    num_grids = int(np.ceil(np.sqrt(N)))
    grid_vals = np.linspace(-1.0 + grid_eps, 1.0 - grid_eps, num_grids)
    xv, yv = np.meshgrid(grid_vals, grid_vals, indexing="xy")
    S = np.column_stack([xv.ravel(), yv.ravel()])
    N_eff = S.shape[0]
    x, y = S[:, 0], S[:, 1]

    def f1(x, y):
        return x

    def f2(x, y):
        return y

    def f3(x, y):
        return x + y

    def f4(x, y):
        return x - y

    def f5(x, y):
        return 0.5 * x + 0.2 * y

    def f6(x, y):
        return 0.2 * x - 0.5 * y

    def f7(x, y):
        return x + 0.1

    def f8(x, y):
        return y - 0.1

    def f9(x, y):
        return 0.7 * x + 0.3 * y

    def f10(x, y):
        return 0.3 * x - 0.7 * y

    def f11(x, y):
        return x**2

    def f12(x, y):
        return y**2

    def f13(x, y):
        return x**2 + y**2

    def f14(x, y):
        return x**2 - y**2

    def f15(x, y):
        return x * y

    def f16(x, y):
        return (x + y) ** 2

    def f17(x, y):
        return (x - y) ** 2

    def f18(x, y):
        return x**2 + 0.5 * y

    def f19(x, y):
        return y**2 - 0.5 * x

    def f20(x, y):
        return x**2 + 0.5 * y**2

    def f21(x, y):
        return x**3

    def f22(x, y):
        return y**3

    def f23(x, y):
        return x**3 + y**3

    def f24(x, y):
        return x**3 - y**3

    def f25(x, y):
        return x**4 + y**2

    def f26(x, y):
        return x**2 + y**4

    def f27(x, y):
        return x**4 + y**4

    def f28(x, y):
        return x**2 * y

    def f29(x, y):
        return x * y**2

    def f30(x, y):
        return x**2 * y**2

    def f31(x, y):
        return (x + 0.3 * y) ** 2

    def f32(x, y):
        return (y - 0.2 * x) ** 2

    def f33(x, y):
        return (x + 0.2) ** 2 + (y - 0.2) ** 2

    def f34(x, y):
        return (x - 0.4) ** 2 + 0.5 * (y + 0.3) ** 2

    def f35(x, y):
        return 0.5 * (x + y) ** 2 + 0.2 * (x - y)

    def f36(x, y):
        return 0.6 * x**2 + 0.4 * y**2 + 0.2 * x * y

    def f37(x, y):
        return 0.4 * x**2 + 0.6 * y**2 - 0.2 * x * y

    def f38(x, y):
        return (x**2 + y**2) ** 2

    def f39(x, y):
        return (x**2 + y**2) ** 3

    def f40(x, y):
        return 0.3 * (x**3 + y**3) + 0.4 * (x + y)

    def f41(x, y):
        return np.exp(-(x**2 + y**2))

    def f42(x, y):
        return np.exp(-2 * (x**2 + y**2))

    def f43(x, y):
        return np.exp(-3 * (x**2 + y**2))

    def f44(x, y):
        return np.exp(-(x**2 + 2 * y**2))

    def f45(x, y):
        return np.exp(-(2 * x**2 + y**2))

    def f46(x, y):
        return np.exp(-((x - 0.3) ** 2 + (y + 0.2) ** 2) / 0.15)

    def f47(x, y):
        return np.exp(-((x + 0.4) ** 2 + (y - 0.4) ** 2) / 0.2)

    def f48(x, y):
        return np.exp(-((x + 0.1) ** 2) / 0.05) * np.exp(-(y**2) / 0.2)

    def f49(x, y):
        return np.exp(-0.8 * (x**2 + y**2)) * (x + y)

    def f50(x, y):
        return (x - y) * np.exp(-0.8 * (x**2 + y**2))

    def f51(x, y):
        return 1.0 / (1.0 + x**2 + y**2)

    def f52(x, y):
        return 1.0 / (1.0 + 2 * x**2 + 0.5 * y**2)

    def f53(x, y):
        return 1.0 / np.sqrt(1.0 + x**2 + y**2)

    def f54(x, y):
        return (x + y) / (1.0 + x**2 + y**2)

    def f55(x, y):
        return (x - y) / (1.0 + x**2 + y**2)

    def f56(x, y):
        return (x**2 + y**2) / (1.0 + x**2 + y**2)

    def f57(x, y):
        return (x**2 - y**2) / (1.0 + x**2 + y**2)

    def f58(x, y):
        return (x + 0.3 * y) / (1.0 + 0.5 * x**2 + 0.2 * y**2)

    def f59(x, y):
        return (0.5 * x - 0.2 * y) / (1.0 + 0.2 * x**2 + 0.8 * y**2)

    def f60(x, y):
        return (x**2 + 0.3 * y**2) / (1.0 + 0.5 * (x**2 + y**2))

    def f61(x, y):
        return np.tanh(x)

    def f62(x, y):
        return np.tanh(y)

    def f63(x, y):
        return np.tanh(x + y)

    def f64(x, y):
        return np.tanh(2 * x - y)

    def f65(x, y):
        return 0.5 * np.tanh(2 * x) + 0.5 * np.tanh(2 * y)

    def f66(x, y):
        return np.tanh(1.5 * y)

    def f67(x, y):
        return 1.0 / (1.0 + np.exp(-3 * (x + 0.5 * y)))

    def f68(x, y):
        return 1.0 / (1.0 + np.exp(-4 * (x - y)))

    def f69(x, y):
        return 0.5 + 0.5 * np.tanh(2 * (x + 0.3 * y))

    def f70(x, y):
        return 0.5 + 0.5 * np.tanh(2 * (y - 0.3 * x))

    def f71(x, y):
        return np.log1p(np.exp(2 * x)) / 2.0

    def f72(x, y):
        return np.log1p(np.exp(2 * y)) / 2.0

    def f73(x, y):
        return np.log1p(np.exp(3 * (x + y))) / 3.0

    def f74(x, y):
        return np.log1p(np.exp(3 * (x - y))) / 3.0

    def f75(x, y):
        return (np.log1p(np.exp(4 * (x + 0.2))) + np.log1p(np.exp(4 * (y - 0.2)))) / 4.0

    def f76(x, y):
        return np.log1p(np.exp(3 * (0.6 * x - 0.4 * y))) / 3.0

    def f77(x, y):
        return (np.log1p(np.exp(2 * x)) - np.log1p(np.exp(-2 * x))) / 4.0

    def f78(x, y):
        return (np.log1p(np.exp(2 * y)) - np.log1p(np.exp(-2 * y))) / 4.0

    def f79(x, y):
        return (np.log1p(np.exp(2 * (x + y))) - np.log1p(np.exp(-2 * (x + y)))) / 4.0

    def f80(x, y):
        return (np.log1p(np.exp(2 * (x - y))) - np.log1p(np.exp(-2 * (x - y)))) / 4.0

    def f81(x, y):
        return np.exp(0.5 * x) - 1.0

    def f82(x, y):
        return np.exp(0.5 * y) - 1.0

    def f83(x, y):
        return np.exp(0.4 * (x + y)) - 1.0

    def f84(x, y):
        return np.exp(0.4 * (x - y)) - 1.0

    def f85(x, y):
        return np.exp(-0.5 * (x**2 + y**2))

    def f86(x, y):
        return (x + y) * np.exp(-0.5 * (x**2 + y**2))

    def f87(x, y):
        return (x - y) * np.exp(-0.5 * (x**2 + y**2))

    def f88(x, y):
        return (x**2 + y**2) * np.exp(-0.5 * (x**2 + y**2))

    def f89(x, y):
        return (x**2 - y**2) * np.exp(-0.5 * (x**2 + y**2))

    def f90(x, y):
        return (0.3 * x + 0.7 * y) * np.exp(-0.8 * (x**2 + y**2))

    def f91(x, y):
        return (x + y + 0.5 * (x**2 + y**2)) * np.exp(-0.5 * (x**2 + y**2))

    def f92(x, y):
        return 0.4 * x + 0.6 * y + 0.2 * x * y

    def f93(x, y):
        return 0.2 + 0.8 * np.exp(-(x**2 + y**2))

    def f94(x, y):
        return 0.3 + 0.7 / (1.0 + (x + 0.4 * y) ** 2)

    def f95(x, y):
        return 0.5 + 0.5 * np.tanh(2 * (x + 0.3 * y))

    def f96(x, y):
        return (x + y) ** 3 / 6.0

    def f97(x, y):
        return (x - y) ** 3 / 6.0

    def f98(x, y):
        return (x + 0.5 * y) ** 2

    def f99(x, y):
        return (0.5 * x - y) ** 2

    def f100(x, y):
        return ((x**2 + y**2) + 0.5 * (x + y)) * np.exp(-(x**2 + y**2))

    basis_fns = [
        f1,
        f2,
        f3,
        f4,
        f5,
        f6,
        f7,
        f8,
        f9,
        f10,
        f11,
        f12,
        f13,
        f14,
        f15,
        f16,
        f17,
        f18,
        f19,
        f20,
        f21,
        f22,
        f23,
        f24,
        f25,
        f26,
        f27,
        f28,
        f29,
        f30,
        f31,
        f32,
        f33,
        f34,
        f35,
        f36,
        f37,
        f38,
        f39,
        f40,
        f41,
        f42,
        f43,
        f44,
        f45,
        f46,
        f47,
        f48,
        f49,
        f50,
        f51,
        f52,
        f53,
        f54,
        f55,
        f56,
        f57,
        f58,
        f59,
        f60,
        f61,
        f62,
        f63,
        f64,
        f65,
        f66,
        f67,
        f68,
        f69,
        f70,
        f71,
        f72,
        f73,
        f74,
        f75,
        f76,
        f77,
        f78,
        f79,
        f80,
        f81,
        f82,
        f83,
        f84,
        f85,
        f86,
        f87,
        f88,
        f89,
        f90,
        f91,
        f92,
        f93,
        f94,
        f95,
        f96,
        f97,
        f98,
        f99,
        f100,
    ]

    basis_idx = rng.choice(len(basis_fns), size=K_spatial, replace=False)

    B_spatial = np.zeros((N_eff, K_spatial))
    for j, idx in enumerate(basis_idx):
        vals = basis_fns[idx](x, y)
        vals = (vals - vals.mean()) / (vals.std() + 1e-8)
        B_spatial[:, j] = vals

    B_const = rng.normal(size=(1, K_const))
    B_const = np.repeat(B_const, N_eff, axis=0)

    B_all = np.concatenate([B_spatial, B_const], axis=1)

    n_genes_spatial = int(round(frac_genes_spatial * p))
    n_genes_const = min(int(round(frac_genes_const * p)), p - n_genes_spatial)

    perm = rng.permutation(p)
    genes_spatial = perm[:n_genes_spatial]
    genes_const = perm[n_genes_spatial : n_genes_spatial + n_genes_const]

    Theta_spatial = np.zeros((p, K_spatial))
    Theta_const = np.zeros((p, K_const))

    for g in genes_spatial:
        k = rng.integers(1, K_spatial + 1)
        idx = rng.choice(K_spatial, size=k, replace=False)
        Theta_spatial[g, idx] = rng.normal(0, 1, size=k)

    for g in genes_const:
        k = rng.integers(1, K_const + 1)
        idx = rng.choice(K_const, size=k, replace=False)
        Theta_const[g, idx] = rng.normal(0, 0.1, size=k)

    Theta_all = np.concatenate([Theta_spatial, Theta_const], axis=1)

    Y = np.empty((N_eff, p))
    Sigma = np.zeros((N_eff, p, p))
    for i in range(N_eff):
        Lambda_i = Theta_all * B_all[i]  # (p, K)
        Sigma_i = Lambda_i @ Lambda_i.T  # (p, p)
        Sigma_i += noise_var * np.eye(p)  # diagonal noise

        Sigma[i] = Sigma_i
        Y[i] = rng.multivariate_normal(mean=np.zeros(p), cov=Sigma_i)

    info = {
        "seed": seed,
        "rng_state": rng.bit_generator.state if save_rng_state else None,
        "noise_var": noise_var,
        "Sigma_array": Sigma,
    }

    return Y, S, info
