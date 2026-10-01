# -*- coding: utf-8 -*-
"""Low-level utilities: renormalization, deterministic seeds, CSV input/output."""
import csv
import hashlib
import os
import numpy as np


def renorm(X, eps=1e-12):
    """Renormalize each row to unit norm (so a dot product equals the cosine)."""
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)


def running_max(values):
    """Running maximum of a curve (monotone envelope).

    In plain terms: we scan the curve from left to right and, at each point, keep the BEST value seen
    so far. The curve can therefore never go back down. This expresses "the best result reachable
    with at most n points" (an attacker can always use fewer). It is a DISPLAY post-processing step,
    not an attack.

    Missing points (NaN, for instance when n exceeds the available data) are left as-is and do not
    enter the computation.
    """
    meilleur = float("-inf")          # smaller than any possible value: nothing seen at the start
    sortie = []
    for v in values:
        if np.isnan(v):               # missing point: leave it blank and skip it
            sortie.append(v)
            continue
        meilleur = max(meilleur, v)   # update the best score seen so far
        sortie.append(meilleur)       # write this best value in place of the raw one
    return np.array(sortie, dtype=float)


def sha_seed(*parts):
    """Deterministic, reproducible integer seed (NOT hash(), which is randomized)."""
    h = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big")


def rng_for(*parts):
    """Deterministic numpy random generator, derived from the given parts."""
    return np.random.default_rng(sha_seed(*parts))


def ensure_dir(path):
    """Create the directory if needed; return the path."""
    os.makedirs(path, exist_ok=True)
    return path


def write_csv(path, header, rows):
    """Write a CSV (header + rows)."""
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
