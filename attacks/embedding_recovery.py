# -*- coding: utf-8 -*-
"""EMBEDDING RECOVERY attack (v' -> e).

Effect: compromises CONFIDENTIALITY. The attacker recovers the plaintext embedding e (the vector
representation of the document) from the stored vector v'. It does not decode the text: it recovers
the embedding, which we measure at the retrieval level (a recovered embedding that returns the same
documents as the plaintext embedding). Any later content inference (e.g. vec2text) is outside the
scope of this attack.

Method: known-plaintext attack (KPA). The attacker holds n aligned pairs (plaintext embedding e,
stored vector v') from a single policy and learns the map v' -> e with a one-shot linear regression
-- this is 'linear inversion' (pseudo-inverse), provided by `_common.fit_linear_map`.

Success: TOP-10 RECOVERY -- the ranking induced by the recovered embeddings vs the plaintext ranking.
Attack cost n* = smallest pair budget at which this recovery (running-max) crosses a threshold.

Shared attack interface:
    result = run(V, C_clair, clair_top, ncorp, nq, grid, k, thresholds)
    -> {"D", "curve", "running_max", "nstar": {threshold: n*}}
"""
import numpy as np

from geoac.io import renorm, running_max
from ._common import topk_indices, recovery_at_k, nstar_from_curve, fit_affine_map

name = "embedding_recovery"


def recovery_curve(V, C_clair, clair_top, ncorp, nq, grid, k):
    """Top-k recovery of the recovered embeddings vs the plaintext, for each budget n in the grid."""
    S_corp, S_q = V[:ncorp], V[ncorp:ncorp + nq]
    vals = []
    for n in grid:
        if n > ncorp:
            vals.append(float("nan"))
            continue
        W, b = fit_affine_map(S_corp[:n], C_clair[:n])       # v' -> e (affine), learned on n pairs
        rank = topk_indices(S_q @ W + b, C_clair, k)         # ranking induced by the recovery
        vals.append(recovery_at_k(rank, clair_top, k))
    return vals


def run(V, C_clair, clair_top, ncorp, nq, grid, k, thresholds):
    """Run the attack on stored vectors V and return the curve, envelope, and n* per threshold."""
    V = renorm(np.asarray(V, dtype=np.float64))
    vals = recovery_curve(V, C_clair, clair_top, ncorp, nq, grid, k)
    return {
        "D": V.shape[1],
        "curve": vals,
        "running_max": list(running_max(np.array(vals, dtype=float))),
        "nstar": {t: nstar_from_curve(vals, grid, t) for t in thresholds},
    }
