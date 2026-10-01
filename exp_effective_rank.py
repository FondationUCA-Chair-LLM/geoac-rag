# -*- coding: utf-8 -*-
"""Effective rank of each encoder's embedding space.

Reports two summaries of how the variance is spread across directions:
  - participation ratio  = (sum of eigenvalues)^2 / sum of eigenvalues^2, i.e. roughly how many
                           directions carry most of the variance;
  - dims @ 90% variance  = number of leading principal directions needed to capture 90% of it.
Both are computed on the covariance of the unit-normalized embeddings. They explain why
reconstruction cost stays low and does not grow with the encoder dimension (Section 5.3): the
embeddings live in a low-dimensional subspace whatever the nominal dimension d.
Output: results/effective_rank.csv
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config  # noqa: E402  (kept for provenance / consistent import path)
from build_embeddings import build_all  # noqa: E402
from geoac.embeddings import load_cache  # noqa: E402


def effective_rank(E):
    """Return (participation_ratio, dims_at_90pct_variance) for a matrix of row embeddings."""
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    w = np.linalg.eigvalsh(np.cov(E.T))
    w = np.clip(w, 0.0, None)[::-1]                      # eigenvalues, descending, non-negative
    pr = float((w.sum() ** 2) / (np.square(w).sum()))
    dims90 = int(np.searchsorted(np.cumsum(w) / w.sum(), 0.90) + 1)
    return pr, dims90


def main():
    encoders = build_all(force=False)                    # reuses caches; no re-encoding
    if not encoders:
        print("No encoder built -- check config.py."); return
    rows = []
    print(f"# effective rank per encoder ({len(encoders)} encoders)")
    for enc in encoders:
        E, _ = load_cache(enc["path"])
        pr, d90 = effective_rank(E)
        rows.append([enc["name"], enc["d"], f"{pr:.1f}", d90])
        print(f"  {enc['name']:<40} d={enc['d']:<5} participation_ratio={pr:.1f}  dims@90%var={d90}")
    outdir = os.path.join(HERE, "results")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "effective_rank.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["encoder", "d", "participation_ratio", "dims_at_90pct_var"])
        w.writerows(rows)
    print(f"[->] {out}")


if __name__ == "__main__":
    main()
