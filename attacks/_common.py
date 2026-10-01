# -*- coding: utf-8 -*-
"""Building blocks shared by the attacks: top-k, recovery, n* threshold, budget grid.

These functions factor out what each attack runner used to re-implement by hand (frontiere, forge,
p01k, dpe_ironcore). They depend only on numpy + geoac.io, so they stay importable even in the
bare WSL environment of the ironcore SDK (where a full `import geoac` used to fail).
"""
import numpy as np

from geoac.io import renorm, running_max


def fit_linear_map(A, B):
    """METHOD shared by both attacks: least-squares linear regression via the Moore-Penrose
    pseudo-inverse, `pinv(A) @ B` (also called 'linear inversion'). This is the tool; the EFFECT depends
    on the direction it is applied in -- embedding recovery (v'->e) or policy impersonation (e->v')."""
    return np.linalg.pinv(A) @ B


def fit_affine_map(A, B):
    """AFFINE regression (with intercept): min_{W,b} ||B - (A W + b)||^2, solved by centering.
    The intercept `b` absorbs the CONSTANT part of the target -- typically the policy anchor, which
    the homogeneous linear map `A W` cannot reproduce. Returns (W, b); predict with `X @ W + b`."""
    a0, b0 = A.mean(axis=0), B.mean(axis=0)
    W = np.linalg.pinv(A - a0) @ (B - b0)
    return W, b0 - a0 @ W


def topk_indices(Q, C, k):
    """Indices of the k nearest (cosine) items in corpus C for each query in Q."""
    return np.argsort(-(renorm(Q) @ renorm(C).T), axis=1)[:, :k]


def recovery_at_k(rank_a, rank_b, k):
    """Mean top-k overlap between two rankings (|A ∩ B| / k), computed per query."""
    return float(np.mean([len(set(rank_a[i]) & set(rank_b[i])) / k for i in range(len(rank_a))]))


def nstar_from_curve(vals, grid, threshold):
    """Smallest pair budget at which the recovery (running-max) crosses `threshold`.

    We apply the running-max (best reachable with at most n pairs) then take the first grid point
    that reaches the threshold. Returns None if the threshold is never crossed.
    """
    rm = running_max(np.array(vals, dtype=float))
    return next((n for n, c in zip(grid, rm) if not np.isnan(c) and c >= threshold), None)


def default_grid(ncorp):
    """Grid of pair budgets (log-spaced), capped by the size of the available corpus."""
    pts = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 600, 800,
           1000, 1200, 1500, 1800, 2100, 2400, 2800, 3200]
    return sorted({p for p in pts if p <= ncorp} | {ncorp})
