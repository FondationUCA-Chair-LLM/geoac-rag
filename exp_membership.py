# -*- coding: utf-8 -*-
"""Membership / policy-hiding -- STORE-ONLY attacker (no pairs, no key) on the
related-work transformations.

Question (paper Section 5.5) : can the store recover which STORED vectors belong to
the same policy, by plain unsupervised clustering, even when isolation holds ?

Protocol (identical to geoac_lab/repro/exp_membership_ari.py, but applied to the VERBATIM
transformations from vendored/ instead of our own constructions) : for each transformation, each
document is transformed with the key of ITS policy (the STORED view, the one the store sees), then
KMeans(m clusters) on the stored vectors and ARI/NMI against the true partition into policies,
averaged over several KMeans seeds. Baseline = clear embeddings (clustering recovers the semantics,
not the policies). The method registry (Trans-RAG, Thuillier/extradim, DCPE, fusion) is the one from
exp_isolation.py : a single source of truth for the transformations and their keys.

Output : results/related_work_membership.csv (transformation, D, ARI_mean, ARI_std, NMI_mean,
NMI_std) + related_work_membership.json (repro).
"""
import os
import sys
import csv
import glob
import json
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)   # bundle root: geoac/, attacks/, vendored/, exp_isolation.py

from geoac.embeddings import load_cache, policies_from_meta       # noqa: E402
from geoac.io import renorm                                       # noqa: E402
# We reuse EXACTLY the isolation transformation registry (same keys per policy,
# same vendored components) so the membership stored view matches the isolation view.
from exp_isolation import make_methods, DEFAULT_LARGE_VAL, SOURCES  # noqa: E402

PER_POLICY = int(os.environ.get("GEOAC_MEMBER_PER_POLICY", "300"))  # balanced sample per policy
N_KMEANS_SEEDS = int(os.environ.get("GEOAC_MEMBER_SEEDS", "5"))


def _cluster_scores(V, labels, m):
    """Mean ARI and NMI (+ std) of KMeans(m) against the true partition, over N seeds."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    aris, nmis = [], []
    for seed in range(N_KMEANS_SEEDS):
        pred = KMeans(n_clusters=m, n_init=10, random_state=seed).fit_predict(V)
        aris.append(adjusted_rand_score(labels, pred))
        nmis.append(normalized_mutual_info_score(labels, pred))
    return float(np.mean(aris)), float(np.std(aris)), float(np.mean(nmis)), float(np.std(nmis))


def _stored_view(tf, E, sample_idx, policies):
    """STORED view : concatenates, policy by policy, the documents transformed by THEIR key.
    Returns (V, labels) where labels is the policy index (ground truth for the clustering)."""
    Vs, labs = [], []
    for i, p in enumerate(policies):
        idx = sample_idx[p]
        Vp = np.asarray(tf(E[idx].astype(np.float64), p), dtype=np.float64)
        Vs.append(Vp)
        labs.extend([i] * len(idx))
    return np.vstack(Vs), np.array(labs)


def main():
    src = os.environ.get("GEOAC_SRC") or glob.glob(os.path.join(HERE, "data", "embeddings_*_d*.npz"))[0]
    E, meta = load_cache(src)
    E = renorm(E.astype(np.float64))
    pol = policies_from_meta(meta)
    policies = sorted(set(pol.tolist()))
    m, d = len(policies), E.shape[1]

    # Balanced sample : PER_POLICY documents per policy (capped at what is available).
    rng = np.random.default_rng(0)
    sample_idx = {}
    for p in policies:
        idx = np.where(pol == p)[0]
        sample_idx[p] = idx[rng.permutation(len(idx))][:PER_POLICY]
    n_docs = sum(len(v) for v in sample_idx.values())

    methods = make_methods(policies, d)

    print(f"# membership related work | d={d}, {m} policies, ~{PER_POLICY}/policy "
          f"({n_docs} docs), {N_KMEANS_SEEDS} KMeans seeds, alpha={DEFAULT_LARGE_VAL:g}")
    print(f"{'transformation':<18}{'D':>6}{'ARI':>18}{'NMI':>18}")

    rows, results = [], {}

    # Baseline : clear embeddings (no transformation) -> clustering recovers the semantics.
    E_base = np.vstack([renorm(E[sample_idx[p]]) for p in policies])
    labels_base = np.concatenate([[i] * len(sample_idx[p]) for i, p in enumerate(policies)])
    a_m, a_s, n_m, n_s = _cluster_scores(E_base, labels_base, m)
    rows.append(["No access control", d, f"{a_m:.4f}", f"{a_s:.4f}", f"{n_m:.4f}", f"{n_s:.4f}"])
    results["No access control"] = {"D": int(d), "ARI_mean": a_m, "ARI_std": a_s,
                                   "NMI_mean": n_m, "NMI_std": n_s}
    print(f"{'No access control':<18}{d:>6}{a_m:>10.3f}+/-{a_s:.3f}{n_m:>10.3f}+/-{n_s:.3f}")

    for name, tf, _sim in methods:
        V, labels = _stored_view(tf, E, sample_idx, policies)
        D = V.shape[1]
        a_m, a_s, n_m, n_s = _cluster_scores(V, labels, m)
        rows.append([name, D, f"{a_m:.4f}", f"{a_s:.4f}", f"{n_m:.4f}", f"{n_s:.4f}"])
        results[name] = {"D": int(D), "ARI_mean": a_m, "ARI_std": a_s,
                         "NMI_mean": n_m, "NMI_std": n_s}
        print(f"{name:<18}{D:>6}{a_m:>10.3f}+/-{a_s:.3f}{n_m:>10.3f}+/-{n_s:.3f}")

    config = {
        "experiment": "related_work_membership",
        "attack": "store-only clustering (KMeans m clusters, ARI/NMI vs true partition)",
        "dataset": os.path.basename(src), "encoder_dim": d, "n_policies": m,
        "per_policy": PER_POLICY, "n_docs": int(n_docs), "n_kmeans_seeds": N_KMEANS_SEEDS,
        "alpha_high_value": DEFAULT_LARGE_VAL, "sources": SOURCES,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    outdir = os.environ.get("GEOAC_OUTDIR", os.path.join(HERE, "results"))
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "related_work_membership.csv")
    out_json = os.path.join(outdir, "related_work_membership.json")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["transformation", "D", "ARI_mean", "ARI_std", "NMI_mean", "NMI_std"])
        w.writerows(rows)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"config": config, "results": results}, f, ensure_ascii=False, indent=2)
    print(f"[->] {out}")
    print(f"[->] {out_json}")


if __name__ == "__main__":
    main()
