"""Simulate gene modules with known SCGs."""

import numpy as np

__all__ = ["simulate_modules"]

MODULES = {"R": 8, "B": 8, "G": 8, "C": 7}
GROUP_A = 4  # genes with a positive second loading per module
TYPES = ("switch and sign", "switch", "sign reversal", "always on", "constant", "zero")


def smooth_step(t):
    """Quintic step from 0 at t = 0 to 1 at t = 1."""
    t = np.clip(t, 0.0, 1.0)
    return t**3 * (10.0 - 15.0 * t + 6.0 * t**2)


def hotspot(S, centre, inner=0.35, outer=0.70):
    """1 within inner of the centre, 0 beyond outer, smooth in between."""
    r = np.sqrt(((S - np.asarray(centre)) ** 2).sum(1))
    return smooth_step((outer - r) / (outer - inner))


def curves(S):
    """Curves g(s) that scale the columns of W, (n, 7)."""
    x, y = S.T
    return np.column_stack(
        [
            smooth_step((-0.30 - x) / 0.6),
            smooth_step((x - 0.05) / 0.6),
            hotspot(S, (-0.5, 0.5)),
            hotspot(S, (0.5, -0.5)),
            smooth_step((0.60 - y) / 1.3),
            smooth_step((y + 0.40) / 1.3),
            np.full(len(S), 0.8),
        ]
    )


def simulate_modules(N, p=40, seed=0, null=False, variance_log_sd=0.0):
    """Simulate y_i ~ N(0, Sigma(s_i)), Sigma(s) = Lambda(s) Lambda(s)^T + D.

    N: number of spots, rounded up to a square grid on (-1, 1)^2. p: genes, at least 31.
    null: hold every correlation constant.
    variance_log_sd: SD of a smooth field added to the log SD of each gene.

    Returns Y (n, p), S (n, 2) and a dict with the truth.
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
    tail = np.zeros(p)  # sign of the second loading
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

    Y = (g * rng.standard_normal((n, 7))) @ W.T + np.sqrt(
        delta_sq
    ) * rng.standard_normal((n, p))
    Lambda = g[:, None, :] * W[None]
    Sigma = Lambda @ Lambda.transpose(0, 2, 1) + np.diag(delta_sq)
    if variance_log_sd > 0:
        freq, phase = rng.uniform(1.0, 3.0, (2, p)), rng.uniform(0, 2 * np.pi, (2, p))
        f = np.sin(S[:, [0]] * freq[0] + phase[0]) + np.sin(
            S[:, [1]] * freq[1] + phase[1]
        )
        c = np.exp(variance_log_sd * (f - f.mean(0)) / f.std(0))
        Y, Sigma = Y * c, Sigma * c[:, :, None] * c[:, None, :]

    j, k = np.triu_indices(p, 1)
    same = (module[j] == module[k]) & (module[j] != "-")
    constant = same & ((module[j] == "C") | null)
    is_scg = same & ~constant
    within = tail[j] == tail[k]
    gradient = module[j] == "G"
    edge_type = np.full(j.size, "zero", dtype="<U15")
    edge_type[constant] = "constant"
    edge_type[is_scg & ~gradient & within] = "switch"
    edge_type[is_scg & ~gradient & ~within] = "switch and sign"
    edge_type[is_scg & gradient & within] = "always on"
    edge_type[is_scg & gradient & ~within] = "sign reversal"
    info = {
        "is_scg": is_scg,
        "edge_type": edge_type,
        "pairs": np.column_stack([j, k]),
        "module": module,
        "W": W,
        "g": g,
        "delta_sq": delta_sq,
        "Sigma_array": Sigma,
    }
    return Y, S, info
