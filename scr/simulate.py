"""Module simulation with a known set of SCGs (adapted from CD-PFM Setting 1).

    y_i ~ N(0, Sigma(s_i)),   Sigma(s) = Lambda(s) Lambda(s)^T + D,
    Lambda(s) = W * g(s) (column by column),   d_j ~ Ga(10, rate 10).

Genes are drawn into four disjoint modules of 8, 8, 8 and 7, each with its own
columns of W, so two genes are correlated only within a module. In the
two-curve modules gene j loads a_j (u_j1 g_1(s), t_j u_j2 g_2(s)), a_j = +-1,
u ~ U(0.5, 1.5), and t_j = +1 for four genes, -1 for the other four. With h the
quintic smooth step, for s = (s1, s2):

    R  regional boundary   h((-.30 - s1) / .6), h((s1 - .05) / .6)
    B  two hotspots        h((.70 - |s - (-.5, .5)|) / .35), h((.70 - |s - (.5, -.5)|) / .35)
    G  gradient            h((.60 - s2) / 1.3), h((s2 + .40) / 1.3)
    C  constant            0.8 (one curve)

The truth follows from the design. A pair is an SCG if and only if both genes
are in R, or both in B, or both in G (84 pairs). Every other pair has an exactly
constant correlation: nonzero within C (21 pairs), zero otherwise.
"""

import numpy as np

__all__ = ["simulate_modules"]

MODULES = {"R": 8, "B": 8, "G": 8, "C": 7}
GROUP_A = 4  # genes with t_j = +1 in each two-curve module
TYPES = ("switch and sign", "switch", "sign reversal", "always on", "constant", "zero")


def smooth_step(t):
    """Quintic smooth step: 0 for t <= 0, 1 for t >= 1."""
    t = np.clip(t, 0.0, 1.0)
    return t**3 * (10.0 - 15.0 * t + 6.0 * t**2)


def hotspot(S, centre, inner=0.35, outer=0.70):
    """1 within ``inner`` of ``centre``, 0 beyond ``outer``, smooth in between."""
    r = np.sqrt(((S - np.asarray(centre)) ** 2).sum(1))
    return smooth_step((outer - r) / (outer - inner))


def curves(S):
    """g(s), (n, 7): two curves each for R, B and G, then one for C."""
    x, y = S.T
    return np.column_stack([
        smooth_step((-0.30 - x) / 0.6), smooth_step((x - 0.05) / 0.6),
        hotspot(S, (-0.5, 0.5)), hotspot(S, (0.5, -0.5)),
        smooth_step((0.60 - y) / 1.3), smooth_step((y + 0.40) / 1.3),
        np.full(len(S), 0.8),
    ])


def simulate_modules(N, p=40, seed=0, null=False, variance_log_sd=0.0):
    """Simulate expression with SCGs known by construction.

    Parameters
    ----------
    N : int
        Number of spots; the square grid on (-1, 1)^2 has ``ceil(sqrt(N))**2``.
    p : int, optional
        Number of genes, at least 31. Defaults to ``40``.
    seed : int, optional
        Draws the modules, signs, loadings, noise variances and data.
    null : bool, optional
        If ``True``, hold every curve at its root-mean-square over the tissue:
        the same modules and pairs, but every correlation is constant (no SCGs).
    variance_log_sd : float, optional
        If positive, multiply gene j by ``exp(variance_log_sd * f_j(s))``, with
        ``f_j`` a smooth field of unit SD. Variances then vary over the tissue
        and every correlation, hence the truth, is unchanged.

    Returns
    -------
    Y : numpy.ndarray, shape (n, p)
    S : numpy.ndarray, shape (n, 2)
    info : dict
        ``is_scg`` (E,), ``edge_type`` (E,) and ``pairs`` (E, 2), in the
        ``np.triu_indices(p, 1)`` order of :func:`scr.identify_scgs`;
        ``module`` (p,), ``W`` (p, 7), ``g`` (n, 7), ``delta_sq`` (p,) and
        ``Sigma_array`` (n, p, p).
    """
    sizes = np.array(list(MODULES.values()))
    if p < sizes.sum():
        raise ValueError(f"the modules need p >= {sizes.sum()}")
    rng = np.random.default_rng(seed)
    m = int(np.ceil(np.sqrt(N)))
    grid = -1.0 + (2.0 * np.arange(1, m + 1) - 1.0) / m
    S = np.stack(np.meshgrid(grid, grid, indexing="xy"), -1).reshape(-1, 2)
    n = len(S)
    g = curves(S)
    if null:
        g = np.tile(np.sqrt((g**2).mean(0)), (n, 1))

    W = np.zeros((p, 7))
    module = np.full(p, "-", dtype="<U1")
    genes, start, col = rng.permutation(p), 0, 0
    tail = np.zeros(p)  # t_j
    for name, size in MODULES.items():
        rows = genes[start : start + size]
        module[rows] = name
        sign = rng.choice([-1.0, 1.0], size=size)
        tail[rows] = np.r_[np.ones(GROUP_A), -np.ones(size - GROUP_A)]
        for h in range(1 if name == "C" else 2):
            u = rng.uniform(0.5, 1.5, size=size)
            W[rows, col + h] = sign * u * (tail[rows] if h else 1.0)
        start, col = start + size, col + (1 if name == "C" else 2)
    delta_sq = rng.gamma(10.0, size=p) / 10.0

    # y = Lambda(s) eta + eps, then the optional rescaling of each gene
    Y = (g * rng.standard_normal((n, 7))) @ W.T + np.sqrt(delta_sq) * rng.standard_normal((n, p))
    Lambda = g[:, None, :] * W[None]
    Sigma = Lambda @ Lambda.transpose(0, 2, 1) + np.diag(delta_sq)
    if variance_log_sd > 0:
        freq, phase = rng.uniform(1.0, 3.0, (2, p)), rng.uniform(0, 2 * np.pi, (2, p))
        f = np.sin(S[:, [0]] * freq[0] + phase[0]) + np.sin(S[:, [1]] * freq[1] + phase[1])
        c = np.exp(variance_log_sd * (f - f.mean(0)) / f.std(0))
        Y, Sigma = Y * c, Sigma * c[:, :, None] * c[:, None, :]

    j, k = np.triu_indices(p, 1)
    same = (module[j] == module[k]) & (module[j] != "-")
    constant = same & ((module[j] == "C") | null)
    is_scg = same & ~constant
    within = tail[j] == tail[k]  # both curves push the pair the same way
    gradient = module[j] == "G"
    edge_type = np.full(j.size, "zero", dtype="<U15")
    edge_type[constant] = "constant"
    edge_type[is_scg & ~gradient & within] = "switch"
    edge_type[is_scg & ~gradient & ~within] = "switch and sign"
    edge_type[is_scg & gradient & within] = "always on"
    edge_type[is_scg & gradient & ~within] = "sign reversal"
    info = {"is_scg": is_scg, "edge_type": edge_type, "pairs": np.column_stack([j, k]),
            "module": module, "W": W, "g": g, "delta_sq": delta_sq, "Sigma_array": Sigma}
    return Y, S, info
