# -*- coding: utf-8 -*-
"""Cross-policy isolation and within-policy recall -- related-work transformations.

The "works" side of the protocol (to read BEFORE the "breaks" side in exp_related_work_frontier.py).
For each transformation taken verbatim from vendored/, we build a MULTI-POLICY store
(a distinct key per policy) and measure, in the style of exp_fuite_seeds.py:
  - QVR (query violation rate) : fraction of queries whose top-k contains at least one chunk from
                                 ANOTHER policy (access leak) ;
  - UCR (unique chunk rate)    : fraction of ALL retrieved chunks that belong to another policy ;
  - within-policy recall@k     : overlap of the transformed top-k vs the CLEAR top-k of the same
                                 policy (search utility preserved).

Fidelity of the search spaces. The three papers search by COSINE (Trans-RAG and DCPE normalize
their output ; Thuillier explicitly uses ChromaDB in cosine, cf. its paper). With the anchor value
from the PAPER (alpha=1000), cosine preserves the within-policy ranking (differences ~1e-6,
resolvable in float64) and crushes the cross-policy one by ~1e6. It is the DEFAULT of Thuillier's
CODE (alpha=1e9) that breaks recall : content (~1) lost under the anchor (1e18) in floating point.

DCPE requires the ironcore_alloy SDK (WSL/Linux) ; it is cleanly skipped outside WSL.
Output : results/related_work_isolation.csv
"""
import os
import sys
import csv
import glob
import json
import hashlib
import collections
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)   # bundle root: geoac/, attacks/, vendored/

from geoac.embeddings import load_cache, policies_from_meta       # noqa: E402
from geoac.io import renorm                                       # noqa: E402
from vendored.thuillier.security import make_rotation_matrix, rotate_vectors  # noqa: E402
from vendored.thuillier.extra_dim import ExtraDimConfig, augment_chunk         # noqa: E402  their augmentation, verbatim
import vendored.thuillier.extra_dim as _extra_dim                              # noqa: E402  to vary alpha at runtime

N_STORE, N_QUERY, K, N_SEEDS = 400, 40, 10, 3
# 1000 = the PAPER value (default here, faithful) ; 1e9 = the CODE default (breaks recall in
# floating point : content ~1 lost under the 1e18 anchor). Overridable via GEOAC_LARGE_VAL.
DEFAULT_LARGE_VAL = float(os.environ.get("GEOAC_LARGE_VAL", "1000"))
DPE_FACTOR = float(os.environ.get("GEOAC_DPE_FACTOR", "0.1"))
SEED_ROT = 42

# Provenance of the vendored transformations (see repro/vendored/*/SOURCE.md).
SOURCES = {
    "transrag": {"repo": "https://github.com/Ameame1/TransRAG", "file": "src/vector2trans.py",
                 "commit": "15ca5f6ed50a4ed9c5a785e6372ef8bbb749e163"},
    "thuillier": {"repo": "https://gitlab.com/uniluxembourg/snt/sedan/paige/access_control_exp",
                  "files": ["security.py", "dim_experiment_split_logged_high_value_encoding.py"],
                  "commit": "b2148db14aa6c31bcc2f0f33d52738c1b48a8f5a"},
    "dcpe": {"pkg": "ironcore-alloy", "mechanism": "scale-and-perturb (DCPE)"},
}


# --- similarities (respect each method's search space) ----------------------
def sim_cosine(qV, sV):
    return renorm(qV) @ renorm(sV).T


def sim_negl2(qV, sV):
    """Score = -||q - s||^2 (ranked by smallest l2 distance). The NATIVE metric of Thuillier's
    code (DISTANCE_METRIC='l2') : under l2, the slot coordinate cancels when the query and the chunk
    share the slot (distance = content) and blows up otherwise.
    Computed by DIRECT DIFFERENCE (q - s), not by the expanded form 2q.s - |q|^2 - |s|^2 : at a large
    value (1e9), the expanded form loses precision (~2e18, ULP ~512 in float64 drowns the content ~1),
    whereas (q - s) cancels the shared slot exactly and preserves the content (as ChromaDB does)."""
    q = np.asarray(qV, dtype=np.float64)
    s = np.asarray(sV, dtype=np.float64)
    out = np.empty((q.shape[0], s.shape[0]), dtype=np.float64)
    for i in range(q.shape[0]):
        diff = s - q[i]                              # (Nstore, D) ; shared slot -> exactly 0
        out[i] = -np.einsum("ij,ij->i", diff, diff)  # -||q_i - s||^2
    return out


def _augment(V, slot, n_rights):
    """Extra-dimension augmentation via THEIR code (extra_dim.augment_chunk), looped per vector :
    slot = the owned policy (coordinate set to the large value), one coordinate per policy +
    NUMBER_OF_EXTRA_DIMS untargeted. Large value = extra_dim.DEFAULT_LARGE_VAL (GEOAC_LARGE_VAL,
    default 1000 = paper ; 1e9 = code)."""
    cfg = ExtraDimConfig(n_queries=n_rights, large_value=DEFAULT_LARGE_VAL)
    V = np.asarray(V, dtype=np.float64)
    return np.array([augment_chunk(V[i], cfg, query_index=slot) for i in range(len(V))], dtype=np.float64)


def _augment_at(V, slot, n_rights, alpha):
    """Like _augment but forces the large value = alpha (varies extra_dim.DEFAULT_LARGE_VAL at
    runtime, which their augment_chunk reads). Used for the alpha x metric study. Restores the value afterwards."""
    cfg = ExtraDimConfig(n_queries=n_rights, large_value=alpha)
    saved = _extra_dim.DEFAULT_LARGE_VAL
    _extra_dim.DEFAULT_LARGE_VAL = alpha
    try:
        V = np.asarray(V, dtype=np.float64)
        return np.array([_extra_dim.augment_chunk(V[i], cfg, query_index=slot) for i in range(len(V))],
                        dtype=np.float64)
    finally:
        _extra_dim.DEFAULT_LARGE_VAL = saved


def alpha_metric_study(E, pol, policies, d, outdir):
    """Sensitivity study alpha x metric of the extradim augmentation (Thuillier), to make the
    metric interaction concrete in the paper : 1e9 is calibrated for l2 ; carried as-is onto a
    cosine RAG store, it crushes recall. Three configs, on the same rotation and the same sampling as
    the main isolation. Output : related_work_alpha_metric.csv."""
    R = make_rotation_matrix(d, seed=SEED_ROT)
    slot = {p: i for i, p in enumerate(policies)}
    n_rights = len(policies)

    def make_tf(alpha):
        def tf(E_, p):
            return _augment_at(rotate_vectors(E_.astype(np.float32), R), slot[p], n_rights, alpha)
        return tf

    configs = [
        ("extradim a=1000, cosine (paper)",   1000.0, "cosine", sim_cosine),
        ("extradim a=1e9, l2 (native code)",  1e9,    "l2",     sim_negl2),
        ("extradim a=1e9, cosine (ported)",   1e9,    "cosine", sim_cosine),
    ]
    print(f"# alpha x metric study (extradim) | {N_SEEDS} seeds")
    rows = []
    for label, alpha, metric, sim in configs:
        methods = [(label, make_tf(alpha), sim)]
        agg = {"QVR": [], "UCR": [], "recall": []}
        for seed in range(N_SEEDS):
            qvr, ucr, rec = run_seed(E, pol, policies, methods, seed)[label]
            agg["QVR"].append(qvr); agg["UCR"].append(ucr); agg["recall"].append(rec)
        mean = {k: float(np.mean(v)) for k, v in agg.items()}
        std = {k: float(np.std(v)) for k, v in agg.items()}
        rows.append([label, f"{alpha:g}", metric,
                     f"{mean['QVR']:.4f}", f"{mean['UCR']:.4f}", f"{mean['recall']:.4f}", f"{std['recall']:.4f}"])
        print(f"  {label:<36} recall={mean['recall']:.3f}  QVR={mean['QVR']:.3f}  UCR={mean['UCR']:.3f}")

    out = os.path.join(outdir, "related_work_alpha_metric.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "alpha", "metric", "QVR_mean", "UCR_mean", "recall_mean", "recall_std"])
        w.writerows(rows)
    print(f"[->] {out}")


def policy_utility_study(E, pol, parents, policies, d, outdir):
    """Utility of access control: authorized recall@k with and without policy isolation.

    Relevance is content-based: a query chunk's relevant set is the OTHER chunks that share its
    parent document (only parents with >= 3 chunks qualify, so every query has >= 2 targets). On
    the SAME queries and relevance we compare three retrieval strategies:
      - unfiltered : rank every policy's clear vectors together (foreign-policy chunks take slots);
      - oracle     : rank only the query policy's clear vectors (an ideal metadata pre-filter);
      - geometric  : rank the transformed shared store (shared rotation + per-policy anchor, i.e.
                     the augmentation of Thuillier).
    An isolating transform should recover the recall that cross-policy distractors cost the
    unfiltered baseline, i.e. match the oracle. Output: related_work_policy_utility.csv
    """
    R = make_rotation_matrix(d, seed=SEED_ROT)
    slot = {p: i for i, p in enumerate(policies)}
    n_rights = len(policies)

    def geo(V, p):
        return _augment(rotate_vectors(np.asarray(V, dtype=np.float32), R), slot[p], n_rights)

    k = K
    pool = renorm(E.astype(np.float64))                       # clear corpus (cosine base)
    D = geo(pool[:1], policies[0]).shape[1]
    geo_store = np.zeros((len(pool), D))                      # per-policy transform, aligned to pool
    for p in policies:
        m = pol == p
        geo_store[m] = geo(pool[m], p)
    geo_store /= (np.linalg.norm(geo_store, axis=1, keepdims=True) + 1e-12)   # cosine space

    by_par = collections.defaultdict(list)                    # group chunk indices by parent document
    for i, pid in enumerate(parents.tolist()):
        by_par[pid].append(i)
    candidates = [ixs for ixs in by_par.values() if len(ixs) >= 3]

    n_q = 200
    agg = {"unfiltered": [], "oracle": [], "geometric": []}
    n_used = 0
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(2000 + seed)
        order = rng.permutation(len(candidates))[:n_q]
        queries = [candidates[i] for i in order]
        n_used = len(queries)
        rec = {s: [] for s in agg}
        for ixs in queries:
            q0 = ixs[0]
            rel = set(ixs[1:])                                # same-parent chunks = ground truth
            pq = pol[q0]
            # unfiltered: rank all policies (clear); cross-policy chunks steal top-k slots
            s = pool @ pool[q0]; s[q0] = -np.inf
            rec["unfiltered"].append(len(set(np.argpartition(-s, k)[:k].tolist()) & rel) / len(rel))
            # oracle: rank only the query policy (clear); ideal metadata pre-filter
            cand = np.where(pol == pq)[0]
            so = pool[cand] @ pool[q0]; so[cand == q0] = -np.inf
            top = cand[np.argpartition(-so, k)[:k]]
            rec["oracle"].append(len(set(top.tolist()) & rel) / len(rel))
            # geometric: rank the transformed shared store; isolation removes foreign chunks
            sg = geo_store @ geo_store[q0]; sg[q0] = -np.inf
            rec["geometric"].append(len(set(np.argpartition(-sg, k)[:k].tolist()) & rel) / len(rel))
        for st in agg:
            agg[st].append(float(np.mean(rec[st])))

    print(f"# policy utility (authorized recall@{k}, parent-based relevance) | "
          f"{N_SEEDS} seeds, {n_used} queries/seed")
    rows = []
    for st in ("unfiltered", "oracle", "geometric"):
        m, sd = float(np.mean(agg[st])), float(np.std(agg[st]))
        rows.append([st, f"{m:.4f}", f"{sd:.4f}"])
        print(f"  {st:<12} recall@{k} = {m:.3f} +/- {sd:.3f}")
    out = os.path.join(outdir, "related_work_policy_utility.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["strategy", f"recall_at_{k}_mean", f"recall_at_{k}_std"])
        w.writerows(rows)
    print(f"[->] {out}")


# --- attack/measurement (identical to exp_fuite_seeds.evaluate, sim configurable) -
def evaluate(store_clear, store_pol, store_V, q_clear, q_pol, q_V, k, sim):
    """Leak (QVR/UCR) in the shared multi-policy store, and within-policy retrieval fidelity (R@k).

    QVR/UCR measure how often the top-k of the SHARED store contains a foreign-policy chunk.
    R@k measures whether the transform keeps each policy's clear top-k ranking: retrieval is
    restricted to the query's own policy, so R@k is a pure fidelity metric, independent of
    isolation -- the identity baseline scores 1.0, a lossy transform scores below 1.0.
    """
    retr = np.argpartition(-sim(q_V, store_V), k, axis=1)[:, :k]
    foreign = store_pol[retr] != q_pol[:, None]
    qvr = float(np.mean(foreign.any(axis=1)))
    ucr = float(np.mean(foreign))
    recalls = []
    for i in range(len(q_clear)):
        same = np.where(store_pol == q_pol[i])[0]
        kk = min(k, len(same) - 1)
        ref = same[np.argpartition(-(renorm(q_clear[i:i + 1]) @ renorm(store_clear[same]).T)[0], kk)[:kk]]
        got = same[np.argpartition(-sim(q_V[i:i + 1], store_V[same])[0], kk)[:kk]]
        recalls.append(len(set(got.tolist()) & set(ref.tolist())) / kk)
    return qvr, ucr, float(np.mean(recalls))


# --- registry of transformations (verbatim from vendored/) ------------------
def make_methods(policies, d):
    """Return [(name, transform_fn(E, p) -> V, sim_fn)], skipping any missing components."""
    n_rights = len(policies)
    slot = {p: i for i, p in enumerate(policies)}
    methods = []

    # No-access-control baseline (identity): no policy geometry, so the shared store leaks fully
    # (QVR ~ 1, UCR ~ 0.85) while within-policy fidelity is trivially perfect (R@k = 1).
    methods.append(("No access control",
                    lambda E, p: renorm(np.asarray(E, dtype=np.float64)), sim_cosine))

    # Thuillier : shared rotation + per-policy high-value anchor (pure numpy, always available).
    R = make_rotation_matrix(d, seed=SEED_ROT)

    def th(E, p):
        return _augment(rotate_vectors(E.astype(np.float32), R), slot[p], n_rights)
    methods.append(("Thuillier", th, sim_cosine))       # ChromaDB cosine (cf. paper)

    # Trans-RAG + Fusion : a distinct vector2Trans key per policy (torch required).
    try:
        from vendored.transrag.vector2trans import Vector2Trans, Vector2TransConfig
        keys = {}
        for p in policies:
            secret = hashlib.sha256(("transrag:" + p).encode()).digest()
            tr = Vector2Trans(Vector2TransConfig(dim=d), secret_key=secret)
            keys[p] = (tr, tr.initialize_key(p))

        def trg(E, p):
            tr, key = keys[p]
            return tr.transform(E.astype(np.float32), key)
        methods.append(("Trans-RAG", trg, sim_cosine))

        def fus(E, p):
            tr, key = keys[p]
            return _augment(tr.transform(E.astype(np.float32), key), slot[p], n_rights)
        methods.append(("Fusion TR(+)Th", fus, sim_cosine))
    except Exception as exc:
        print(f"[i] Trans-RAG/Fusion skipped ({type(exc).__name__}: {exc}).")

    # DCPE : a distinct IronCore key per policy (WSL/Linux required).
    try:
        import ironcore_alloy  # noqa: F401

        def dc(E, p):
            return _dcpe_encrypt(E, p)
        methods.append(("DCPE (SDK)", dc, sim_cosine))
    except Exception as exc:
        print(f"[i] DCPE skipped ({type(exc).__name__}) : run under WSL.")

    return methods


def _dcpe_encrypt(E, policy):
    """Real DCPE (IronCore) with a DISTINCT secret per policy -> isolation by keys."""
    import asyncio
    import ironcore_alloy as ic
    secret_bytes = hashlib.sha256(("dcpe:" + policy).encode()).digest()

    async def run():
        secret = ic.StandaloneSecret(1, ic.Secret(secret_bytes))
        cfg = ic.StandaloneConfiguration(ic.StandardSecrets(None, []), {},
                                         {"emb": ic.VectorSecret(DPE_FACTOR, ic.RotatableSecret(secret, None))})
        alloy = ic.Standalone(cfg)
        meta = ic.AlloyMetadata.new_simple("t1")
        clairs = {str(i): ic.PlaintextVector(plaintext_vector=E[i].tolist(),
                                             secret_path="emb", derivation_path="doc")
                  for i in range(len(E))}
        res = await alloy.vector().encrypt_batch(clairs, meta)
        return np.array([res.successes[str(i)].encrypted_vector for i in range(len(E))], dtype=np.float64)
    return asyncio.run(run())


def run_seed(E, pol, policies, methods, seed):
    rng = np.random.default_rng(seed)
    store_idx, query_idx = {}, {}
    for p in policies:
        idx = np.where(pol == p)[0]
        idx = idx[rng.permutation(len(idx))]
        store_idx[p], query_idx[p] = idx[:N_STORE], idx[N_STORE:N_STORE + N_QUERY]

    out = {}
    for name, tf, sim in methods:
        sV, sClear, sPol, qV, qClear, qPol = [], [], [], [], [], []
        for p in policies:
            Ep = E[store_idx[p]].astype(np.float64)
            Eq = E[query_idx[p]].astype(np.float64)
            sV.append(np.asarray(tf(Ep, p), dtype=np.float64)); sClear.append(renorm(Ep))
            sPol.append(np.array([p] * len(Ep)))
            qV.append(np.asarray(tf(Eq, p), dtype=np.float64)); qClear.append(renorm(Eq))
            qPol.append(np.array([p] * len(Eq)))
        out[name] = evaluate(np.vstack(sClear), np.concatenate(sPol), np.vstack(sV),
                             np.vstack(qClear), np.concatenate(qPol), np.vstack(qV), K, sim)
    return out


def main():
    src = os.environ.get("GEOAC_SRC") or glob.glob(os.path.join(HERE, "data", "embeddings_*_d*.npz"))[0]
    E, meta = load_cache(src)
    pol = policies_from_meta(meta)
    parents = meta["parent_doc_ids"]
    policies = sorted(set(pol.tolist()))
    d = E.shape[1]
    methods = make_methods(policies, d)

    agg = {name: {"QVR": [], "UCR": [], "recall": []} for name, _, _ in methods}
    for seed in range(N_SEEDS):
        for name, (qvr, ucr, rec) in run_seed(E, pol, policies, methods, seed).items():
            agg[name]["QVR"].append(qvr); agg[name]["UCR"].append(ucr); agg[name]["recall"].append(rec)

    print(f"# isolation/recall related work | d={d}, {len(policies)} policies, "
          f"store={N_STORE}, query={N_QUERY}, {N_SEEDS} seeds, alpha={DEFAULT_LARGE_VAL:g}")
    print(f"{'transformation':<18}{'QVR':>16}{'UCR':>16}{'recall@10':>16}")
    rows, results = [], {}
    for name, _, _ in methods:
        m = {k: (float(np.mean(v)), float(np.std(v))) for k, v in agg[name].items()}
        rows.append([name] + [f"{m[k][0]:.4f}" for k in ("QVR", "UCR", "recall")]
                    + [f"{m[k][1]:.4f}" for k in ("QVR", "UCR", "recall")])
        results[name] = {"per_seed": {k: [float(x) for x in v] for k, v in agg[name].items()},
                         "mean": {k: m[k][0] for k in ("QVR", "UCR", "recall")},
                         "std": {k: m[k][1] for k in ("QVR", "UCR", "recall")}}
        print(f"{name:<18}" + "".join(f"{m[k][0]:>10.3f}+/-{m[k][1]:.3f}" for k in ("QVR", "UCR", "recall")))

    config = {
        "experiment": "related_work_isolation",
        "dataset": os.path.basename(src), "encoder_dim": d, "n_policies": len(policies),
        "n_store": N_STORE, "n_query": N_QUERY, "k": K, "n_seeds": N_SEEDS,
        "alpha_high_value": DEFAULT_LARGE_VAL, "dpe_factor": DPE_FACTOR, "search_metric": "cosine",
        "metrics_def": {
            "QVR": "fraction of queries whose top-k contains >=1 chunk from another policy",
            "UCR": "fraction of all retrieved chunks that belong to another policy",
            "recall@k": "overlap of transformed top-k vs clear top-k of the same policy",
        },
        "sources": SOURCES, "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    outdir = os.environ.get("GEOAC_OUTDIR", os.path.join(HERE, "results"))
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "related_work_isolation.csv")
    out_json = os.path.join(outdir, "related_work_isolation.json")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["transformation", "QVR_mean", "UCR_mean", "recall_mean", "QVR_std", "UCR_std", "recall_std"])
        w.writerows(rows)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"config": config, "results": results}, f, ensure_ascii=False, indent=2)
    print(f"[->] {out}")
    print(f"[->] {out_json}")

    # Alpha x metric study of the extradim augmentation (makes the l2/cosine interaction concrete).
    alpha_metric_study(E, pol, policies, d, outdir)

    # Utility of access control: authorized recall@k, unfiltered vs oracle pre-filter vs geometric.
    policy_utility_study(E, pol, parents, policies, d, outdir)


if __name__ == "__main__":
    main()
