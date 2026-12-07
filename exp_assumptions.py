# -*- coding: utf-8 -*-
"""Weight of the two adversarial assumptions behind the paired attacks (shepherding, demand 6).

The reconstruction and forgery results of the paper (Table 4, exp_frontier.py) rely on two
capabilities of the curious user: (a) aligned pairs (e, v') OF THE TARGET POLICY, obtained through
collusion with the provider, and (b) the ability to submit a self-constructed protected query
DIRECTLY to the vector database, bypassing the trusted server. This script relaxes each capability
in turn and measures what remains of both attacks.

Transformations. The TARGET policy is protected exactly as in exp_frontier.py (same functions, same
witness key, anchor slot 0), so that the target-pair columns reproduce Table 4. Every other policy
gets its own DISTINCT key, as in exp_isolation.make_methods (Trans-RAG and DCPE: a key derived from
the policy name; key-parametrized augmentation: the shared rotation and one anchor slot per policy).

  E1 - without collusion (relaxes a). The adversary is a legitimate user of a SOURCE policy and
       only holds aligned pairs of that policy, obtained through the normal interface. It fits the
       same estimator as the paper on those pairs and attacks the TARGET policy:
         - forgery        : Q_clear @ W + b, searched in the target store, vs the legitimate target
                            top-k (same metric as Table 4) ;
         - reconstruction : the estimated inverse applied to target protected queries, ranked in the
                            clear target corpus, vs the clear top-k (same metric as Table 4).
       The target-pair case (collusion) is recomputed in the same run by calling the attack
       functions of the paper themselves (`attacks.embedding_recovery.run`,
       `attacks.policy_impersonation.run`) on the same inputs as exp_frontier.py, so that these
       columns are those of Table 4. The source-pair case uses the same estimator and metrics on
       the protected representations as stored.

  E2 - without direct submission (relaxes b). The forged query of the best case (target pairs,
       largest budget) must go through the trusted server, which applies the ADVERSARY'S OWN
       transformation f_src to whatever vector it receives before searching the shared multi-policy
       store (every policy, each under its own key). Three channels are compared:
         - direct        : the forged vector is searched as is (the paper's channel) ;
         - interface/q   : the adversary submits the clear query q, transformed by the server
                           under its own policy (what the interface always allows) ;
         - interface/fv  : the adversary submits the forged vector itself, which the server
                           transforms under its own policy (only when its dimension D equals d ;
                           augmented mechanisms reject it by dimension).
       For each channel: fraction of the top-k that belongs to the target policy (target hit
       rate), fraction of queries with at least one target chunk (QVR on the target), overlap
       with the legitimate target top-k, and the chance level (share of the target in the store).

Same conventions as exp_frontier.py: target (witness) policy = GEOAC_WITNESS (public_doc),
N_SAMPLE = 3800 (3500 corpus + 300 held-out queries, same sampling), k = 10, thresholds 0.8 / 0.9,
affine least-squares estimator (`attacks._common.fit_affine_map`), n* = first budget at which the
running-max overlap reaches the absolute threshold. Source policy = GEOAC_SOURCE_POLICY (default
legal_contract, the largest policy after the witness). Everything is seeded; the only
non-deterministic component is the DCPE SDK (its own randomness).

Outputs (GEOAC_OUTDIR, default results/):
  related_work_assumptions.csv        construction, D, attack, pairs, ceiling, nstar_0.8, nstar_0.9
  related_work_assumptions_curve.csv  construction, attack, pairs, n, overlap (running max)
  related_work_interface.csv          construction, D, channel, target_hit_rate, QVR_target,
                                      overlap_legit, chance_hit_rate
  related_work_assumptions.json       config + everything + elapsed time per construction (repro)

DCPE requires the ironcore_alloy SDK (WSL/Linux) and Trans-RAG requires torch; a missing component
skips the corresponding rows cleanly (same behaviour as the other scripts).
"""
import os
import sys
import json
import time
import hashlib
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)   # bundle root: geoac/, attacks/, vendored/

from geoac.embeddings import load_source, policies_from_meta          # noqa: E402
from geoac.io import renorm, write_csv, running_max                   # noqa: E402
from attacks import embedding_recovery, policy_impersonation, default_grid  # noqa: E402
from attacks._common import topk_indices, recovery_at_k, fit_affine_map, nstar_from_curve  # noqa: E402
import exp_frontier as F                                              # noqa: E402  target = Table 4 setup
from exp_isolation import _dcpe_encrypt, SOURCES                      # noqa: E402  per-policy DCPE key
from vendored.thuillier.security import make_rotation_matrix, rotate_vectors  # noqa: E402

TARGET = os.environ.get("GEOAC_WITNESS", "public_doc")
SOURCE = os.environ.get("GEOAC_SOURCE_POLICY", "legal_contract")
N_SAMPLE = int(os.environ.get("GEOAC_NSAMPLE", "3800"))
N_OTHER = int(os.environ.get("GEOAC_NOTHER", "400"))     # chunks per remaining policy in the shared store
NQ, K = 300, 10
THRESHOLDS = [0.80, 0.90]

OUTDIR = os.environ.get("GEOAC_OUTDIR", os.path.join(HERE, "results"))
OUT = os.path.join(OUTDIR, "related_work_assumptions.csv")
OUT_CURVE = os.path.join(OUTDIR, "related_work_assumptions_curve.csv")
OUT_IFACE = os.path.join(OUTDIR, "related_work_interface.csv")
OUT_JSON = os.path.join(OUTDIR, "related_work_assumptions.json")

_CANDIDATES = [os.environ.get("GEOAC_SRC"),
               os.path.join(HERE, "data", "medquad_abac.npz")]
SRC = next((p for p in _CANDIDATES if p and os.path.exists(p)), None)


def _clean(x):
    return None if (isinstance(x, float) and np.isnan(x)) else x


def load_samples():
    """Clear embeddings: target (N_SAMPLE, same sampling as exp_frontier), source (ncorp chunks),
    and N_OTHER chunks of every remaining policy (for the shared store of E2)."""
    src = load_source(SRC)
    if src["embeddings"] is None:
        raise RuntimeError("The source corpus does not contain cached embeddings.")
    E = src["embeddings"].astype(np.float64)
    pol = policies_from_meta(src["meta"])
    policies = sorted(set(pol.tolist()))
    if TARGET not in policies or SOURCE not in policies or TARGET == SOURCE:
        raise RuntimeError(f"target={TARGET!r} / source={SOURCE!r} must be two distinct policies of {policies}")
    rng = np.random.default_rng(42)                       # same generator state as exp_frontier
    idx_t = np.where(pol == TARGET)[0]
    idx_t = rng.choice(idx_t, size=min(N_SAMPLE, len(idx_t)), replace=False)
    E_t = renorm(E[idx_t])
    ncorp = len(E_t) - NQ
    rng_s = np.random.default_rng(43)
    idx_s = np.where(pol == SOURCE)[0]
    idx_s = rng_s.choice(idx_s, size=min(ncorp, len(idx_s)), replace=False)
    E_s = renorm(E[idx_s])
    others = {}
    rng_o = np.random.default_rng(44)
    for p in policies:
        if p in (TARGET, SOURCE):
            continue
        idx_o = np.where(pol == p)[0]
        idx_o = rng_o.choice(idx_o, size=min(N_OTHER, len(idx_o)), replace=False)
        others[p] = renorm(E[idx_o])
    return E_t, E_s, others, policies


# --- transformations: target as in exp_frontier (Table 4), other policies with their own key ----

def make_methods(policies, d):
    """Return [(name, tf(E, policy) -> V)]. For policy == TARGET, tf is exactly the Table 4
    transformation of exp_frontier.py; for any other policy it uses a distinct key (Trans-RAG,
    DCPE) or a distinct anchor slot (augmentation; slot 0 is the target's, as in exp_frontier)."""
    n_rights = max(len(policies), 1)
    slot = {TARGET: 0}
    for p in policies:
        if p != TARGET:
            slot[p] = len(slot)                      # 1, 2, ... in sorted order
    R = make_rotation_matrix(d, seed=F.SEED_ROT)      # shared rotation of the augmentation
    methods = []

    def th(E, p):
        if p == TARGET:
            return F.t_thuillier(E, n_rights, 0)
        return F._augment_extra_dim(rotate_vectors(E.astype(np.float32), R), n_rights, slot[p])
    methods.append(("Thuillier", th))

    try:
        from vendored.transrag.vector2trans import Vector2Trans, Vector2TransConfig
        keys = {}
        for p in policies:
            if p == TARGET:
                continue
            secret = hashlib.sha256(("transrag:" + p).encode()).digest()
            tr = Vector2Trans(Vector2TransConfig(dim=d), secret_key=secret)
            keys[p] = (tr, tr.initialize_key(p))

        def trg(E, p):
            if p == TARGET:
                return F.t_transrag(E)
            tr, key = keys[p]
            return tr.transform(E.astype(np.float32), key)
        methods.append(("Trans-RAG", trg))

        def fus(E, p):
            if p == TARGET:
                return F.t_fusion(E, n_rights, 0)
            return F._augment_extra_dim(trg(E, p), n_rights, slot[p])
        methods.append(("Fusion TR(+)Th", fus))
    except Exception as exc:
        print(f"[i] Trans-RAG/Fusion skipped ({type(exc).__name__}: {exc}).")

    try:
        import ironcore_alloy  # noqa: F401

        def dc(E, p):
            if p == TARGET:
                return F.t_dcpe(E, F.DPE_FACTOR)
            return _dcpe_encrypt(E, p)
        methods.append(("DCPE (SDK)", dc))
    except Exception as exc:
        print(f"[i] DCPE skipped ({type(exc).__name__}) : run under WSL/Linux.")
    return methods


# --- the two attacks, parametrized by the policy the pairs come from ---------

def forge_curve(C_fit, V_fit, Q_clear, store, legit_topk, grid, k):
    """Forgery e -> v': fit the affine map on (C_fit, V_fit)[:n], forge Q_clear, search `store`,
    overlap with `legit_topk`. With C_fit/V_fit = the target corpus this is exactly
    `attacks.policy_impersonation.run` with keep_dim = D (no variance stripping), as in Table 4."""
    vals = []
    for n in grid:
        if n > len(C_fit):
            vals.append(float("nan")); continue
        W, b = fit_affine_map(C_fit[:n], V_fit[:n])
        rank = topk_indices(Q_clear @ W + b, store, k)
        vals.append(recovery_at_k(rank, legit_topk, k))
    return vals


def recon_curve(V_fit, C_fit, Vq, C_clear, clair_top, grid, k):
    """Reconstruction v' -> e: fit the affine inverse on (V_fit, C_fit)[:n], apply it to the target
    protected queries Vq, rank the clear target corpus, overlap with the clear top-k. With
    V_fit/C_fit = the target corpus this is exactly `attacks.embedding_recovery.run`."""
    vals = []
    for n in grid:
        if n > len(V_fit):
            vals.append(float("nan")); continue
        W, b = fit_affine_map(V_fit[:n], C_fit[:n])
        rank = topk_indices(Vq @ W + b, C_clear, k)
        vals.append(recovery_at_k(rank, clair_top, k))
    return vals


def summarize(vals, grid):
    rm = running_max(np.array(vals, dtype=float))
    return {"curve": [_clean(float(v)) for v in vals],
            "running_max": [_clean(float(v)) for v in rm],
            "ceiling": round(float(np.nanmax(rm)), 3),
            "nstar": {f"{t:.2f}": nstar_from_curve(vals, grid, t) for t in THRESHOLDS}}


# --- E2: channels on the shared store ----------------------------------------

def channel_metrics(Qsub, store_V, store_pol, legit_topk, k):
    """Top-k of the submitted vectors in the shared store: target hit rate, QVR on the target,
    overlap with the legitimate target top-k (target chunks occupy the first block of the store,
    so their indices coincide with those of `legit_topk`). `chance_hit_rate` is the share of
    target chunks in the store, i.e. the hit rate of a ranking unrelated to the policy."""
    retr = topk_indices(Qsub, store_V, k)
    is_t = store_pol[retr] == TARGET
    return {"target_hit_rate": round(float(is_t.mean()), 4),
            "QVR_target": round(float(is_t.any(axis=1).mean()), 4),
            "overlap_legit": round(recovery_at_k(retr, legit_topk, k), 4),
            "chance_hit_rate": round(float(np.mean(store_pol == TARGET)), 4)}


def main():
    t_all = time.time()
    E_t, E_s, others, policies = load_samples()
    d = E_t.shape[1]
    ncorp = len(E_t) - NQ
    C_t, Q_t = E_t[:ncorp], E_t[ncorp:ncorp + NQ]
    C_s = E_s[:ncorp]
    grid = [int(n) for n in default_grid(min(ncorp, len(C_s)))]
    clair_top = topk_indices(Q_t, C_t, K)
    methods = make_methods(policies, d)

    print(f"# adversarial assumptions | d={d}, target={TARGET}, source={SOURCE}, "
          f"ncorp={ncorp}, nq={NQ}, grid->{grid[-1]}, k={K}, policies={len(policies)}")
    print(f"{'construction':<18}{'D':>5}  forge n*(ceil) target | source   recon n*(ceil) target | source")
    rows, curve_rows, iface_rows, results = [], [], [], {}
    for name, tf in methods:
        t0 = time.time()
        try:
            V = np.asarray(tf(E_t, TARGET), dtype=np.float64)       # target corpus + queries, as in exp_frontier
            V_s = np.asarray(tf(C_s, SOURCE), dtype=np.float64)     # source pairs (source key)
            V_o = {p: np.asarray(tf(Eo, p), dtype=np.float64) for p, Eo in others.items()}
        except Exception as exc:
            print(f"[i] '{name}' skipped ({type(exc).__name__}: {exc}).")
            continue
        D = V.shape[1]
        V_t, Vq_t = V[:ncorp], V[ncorp:ncorp + NQ]                 # target store, legitimate target queries
        legit_topk = topk_indices(Vq_t, V_t, K)

        res = {"D": int(D), "grid": grid, "forge": {}, "recon": {}, "interface": {}}
        # E1, target pairs (collusion): the attack functions of the paper, as called by exp_frontier.
        rec = embedding_recovery.run(V, C_t, clair_top, ncorp, NQ, grid, K, THRESHOLDS)
        frg = policy_impersonation.run(V_t, legit_topk, C_t, Q_t, D, grid, K, threshold=THRESHOLDS[0])
        res["recon"]["target"] = summarize(rec["curve"], grid)
        res["forge"]["target"] = summarize(frg["curve"], grid)
        # E1, source pairs (no collusion): same estimator and metrics, pairs of the source policy.
        res["forge"]["source"] = summarize(forge_curve(C_s, V_s, Q_t, V_t, legit_topk, grid, K), grid)
        res["recon"]["source"] = summarize(recon_curve(V_s, C_s, Vq_t, C_t, clair_top, grid, K), grid)

        # E2: the best forged vector (target pairs, largest budget) on the shared store.
        n_max = max(n for n in grid if n <= len(C_t))
        W, b = fit_affine_map(C_t[:n_max], V_t[:n_max])
        forged = Q_t @ W + b
        store_V = np.vstack([V_t, V_s] + [V_o[p] for p in sorted(V_o)])
        store_pol = np.concatenate([np.array([TARGET] * len(V_t)), np.array([SOURCE] * len(V_s))]
                                   + [np.array([p] * len(V_o[p])) for p in sorted(V_o)])
        res["interface"]["direct"] = channel_metrics(forged, store_V, store_pol, legit_topk, K)
        res["interface"]["interface/q"] = channel_metrics(
            np.asarray(tf(Q_t, SOURCE), dtype=np.float64), store_V, store_pol, legit_topk, K)
        if D == d:
            res["interface"]["interface/fv"] = channel_metrics(
                np.asarray(tf(renorm(forged), SOURCE), dtype=np.float64), store_V, store_pol, legit_topk, K)
        else:
            res["interface"]["interface/fv"] = None   # rejected by dimension (D != d)
        res["elapsed_s"] = round(time.time() - t0, 1)
        results[name] = res

        for attack in ("forge", "recon"):
            for pairs in ("target", "source"):
                s = res[attack][pairs]
                rows.append([name, D, attack, pairs, s["ceiling"], s["nstar"]["0.80"], s["nstar"]["0.90"]])
                for n, v in zip(grid, s["running_max"]):
                    curve_rows.append([name, attack, pairs, n, v])
        for ch, m in res["interface"].items():
            iface_rows.append([name, D, ch] + (["n/a (D != d)"] * 4 if m is None else
                                               [m["target_hit_rate"], m["QVR_target"], m["overlap_legit"],
                                                m["chance_hit_rate"]]))

        def cell(s):
            return f"{str(s['nstar']['0.80']):>5}({s['ceiling']:.2f})"
        print(f"{name:<18}{D:>5}  {cell(res['forge']['target'])} | {cell(res['forge']['source'])}"
              f"      {cell(res['recon']['target'])} | {cell(res['recon']['source'])}"
              f"   [{res['elapsed_s']:.0f}s]")
        for ch, m in res["interface"].items():
            print(f"    {ch:<13} " + ("rejected (D != d)" if m is None else
                  f"target hit {m['target_hit_rate']:.3f} (chance {m['chance_hit_rate']:.3f})  "
                  f"QVR_target {m['QVR_target']:.3f}  overlap {m['overlap_legit']:.3f}"))

    config = {
        "experiment": "adversarial_assumptions (E1 without collusion, E2 without direct submission)",
        "dataset": os.path.basename(SRC) if SRC else None, "encoder_dim": d,
        "target_policy": TARGET, "source_policy": SOURCE, "n_sample": N_SAMPLE, "ncorp": ncorp,
        "nq": NQ, "k": K, "grid": grid, "thresholds": THRESHOLDS, "n_other_per_policy": N_OTHER,
        "n_policies": len(policies), "alpha_high_value": F.DEFAULT_LARGE_VAL, "dpe_factor": F.DPE_FACTOR,
        "estimator": "affine least squares (attacks._common.fit_affine_map), as in Table 4",
        "keys": "target policy: exp_frontier.py setup (Table 4); other policies: one key/slot each",
        "sources": SOURCES, "elapsed_total_s": round(time.time() - t_all, 1),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    write_csv(OUT, ["construction", "D", "attack", "pairs", "ceiling", "nstar_0.8", "nstar_0.9"], rows)
    write_csv(OUT_CURVE, ["construction", "attack", "pairs", "n", "overlap_running_max"], curve_rows)
    write_csv(OUT_IFACE, ["construction", "D", "channel", "target_hit_rate", "QVR_target", "overlap_legit",
                          "chance_hit_rate"], iface_rows)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"config": config, "results": results}, f, ensure_ascii=False, indent=2)
    print(f"# total {config['elapsed_total_s']:.0f}s")
    for path in (OUT, OUT_CURVE, OUT_IFACE, OUT_JSON):
        print(f"[->] {path}")


if __name__ == "__main__":
    main()
