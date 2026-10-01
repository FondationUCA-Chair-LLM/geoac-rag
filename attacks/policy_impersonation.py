# -*- coding: utf-8 -*-
"""POLICY IMPERSONATION attack (e -> v').

Effect: compromises ACCESS CONTROL. The attacker, WITHOUT the key, learns the policy's transformation
and applies it to their own queries to impersonate an authorized user and reach the documents of that
policy.

Method: lacking the key, they cannot cleanly strip the noise block; their best statistical option is
to strip it by VARIANCE (keep the lowest-variance coordinates), then learn the map plaintext -> this
view by linear regression ('linear inversion', `_common.fit_linear_map`) and forge the query.

Success: TOP-10 RECOVERY between the top-k of the forged query and the top-k of the legitimate user.
It is read as a recovery CEILING (max of the curve) plus the budget n* needed to reach the absolute
threshold 0.8 (same rule as embedding recovery).
On GeoAC-RAG with paired noise, variance stripping fails, so the ceiling stays low (~0.7).

Shared interface:
    result = run(V_full, legit_topk, C_clear, Q_clear, keep_dim, grid, k)
    -> {"D", "curve", "ceiling", "nstar"}
"""
import numpy as np

from geoac.io import renorm, running_max
from ._common import topk_indices, recovery_at_k, fit_affine_map, nstar_from_curve

name = "policy_impersonation"


def variance_strip(V_full, keep_dim):
    """Attacker's keyless view: keep the `keep_dim` coordinates of LOWEST variance."""
    keep = np.argsort(V_full.var(0))[:keep_dim]
    return renorm(V_full[:, keep])


def impersonation_curve(C_clear, Q_clear, store_att, legit_topk, grid, k):
    """Top-k recovery of the forged top-k (Q @ W) vs the legitimate top-k, for each budget n."""
    curve = []
    for n in grid:
        W, b = fit_affine_map(C_clear[:n], store_att[:n])    # plaintext -> stripped view (affine, with intercept)
        rank = topk_indices(Q_clear @ W + b, store_att, k)   # top-k of the forged query
        curve.append(recovery_at_k(rank, legit_topk, k))
    return list(running_max(np.array(curve, dtype=float)))


def run(V_full, legit_topk, C_clear, Q_clear, keep_dim, grid, k, threshold=0.8):
    """Run the impersonation and return the curve, recovery ceiling, and budget n*.

    n* follows the SAME rule as embedding recovery (`_common.nstar_from_curve`): the smallest budget
    at which the running-max recovery reaches the ABSOLUTE `threshold` (0.8 in the paper). An earlier
    version used a relative rule (90% of the attack's own ceiling), which is not what the paper defines
    and which biases mechanism comparisons (stricter for high-ceiling attacks, looser for capped ones)."""
    store_att = variance_strip(np.asarray(V_full, dtype=float), keep_dim)
    curve = impersonation_curve(C_clear, Q_clear, store_att, legit_topk, grid, k)
    ceiling = max(curve)
    return {"D": int(np.asarray(V_full).shape[1]), "curve": curve,
            "ceiling": round(ceiling, 3), "nstar": nstar_from_curve(curve, grid, threshold),
            "threshold": threshold}
