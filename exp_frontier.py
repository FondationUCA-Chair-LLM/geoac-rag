# -*- coding: utf-8 -*-
"""Reconstruction frontier (KPA paired attack) for the related-work transformations.

We apply four transformations taken VERBATIM from `vendored/` to OUR MiniLM embeddings, then
measure the inversion cost n* (the smallest number of aligned pairs at which the reconstructed
embedding v'->e recovers the clear-text top-k ranking), using the same harness as our own
constructions (`attacks.embedding_recovery`). The four transformations:

  - Trans-RAG        : the FULL `vector2Trans` (permutation, blinding, tanh, QR rotation,
                       blinding, inverse permutation ; 3 stages). vendored/transrag/.
  - Thuillier        : QR rotation (security.py) + dimension augmentation via THEIR function
                       augment_chunk (vendored/thuillier/extra_dim.py, extracted verbatim ; one slot per
                       policy ; large value = 1000 (paper) by default, 1e9 (code) via GEOAC_LARGE_VAL).
  - DCPE             : scale-and-perturb (IronCore SDK). Requires WSL/Linux, otherwise skipped.
  - Fusion TR (+) Th : locked order -> vector2Trans FIRST, augmentation SECOND.

Output : results/related_work_frontier.csv (construction, D, seuil, n*).
"""
import os
import sys
import json
from datetime import datetime

import numpy as np

# bundle root: geoac/, attacks/ and vendored/ all live here.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from geoac.embeddings import load_source, policies_from_meta
from geoac.io import renorm, write_csv
from attacks import embedding_recovery, policy_impersonation, default_grid
from attacks._common import topk_indices

from vendored.thuillier.security import make_rotation_matrix, rotate_vectors
from vendored.thuillier.extra_dim import ExtraDimConfig, augment_chunk  # their augmentation, verbatim

# --- Parameters (same conventions as attack_embedding_recovery.py) ----------
WITNESS = os.environ.get("GEOAC_WITNESS", "public_doc")
N_SAMPLE = int(os.environ.get("GEOAC_NSAMPLE", "3800"))
NQ, K = 300, 10
THRESHOLDS = [0.80, 0.90]
DPE_FACTOR = float(os.environ.get("GEOAC_DPE_FACTOR", "0.1"))
DEFAULT_LARGE_VAL = float(os.environ.get("GEOAC_LARGE_VAL", "1000"))  # paper=1000 (default), code=1e9
SEED_ROT = 42

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.environ.get("GEOAC_OUTDIR", os.path.join(HERE, "results"))
OUT = os.path.join(OUTDIR, "related_work_frontier.csv")             # reconstruction: n* summary
OUT_CURVE = os.path.join(OUTDIR, "related_work_frontier_curve.csv")  # reconstruction: curves
OUT_FORGE = os.path.join(OUTDIR, "related_work_forge.csv")           # forge: ceiling + n*
OUT_FORGE_CURVE = os.path.join(OUTDIR, "related_work_forge_curve.csv")  # forge: curves
OUT_JSON = os.path.join(OUTDIR, "related_work_frontier.json")        # everything (repro)

_CANDIDATES = [os.environ.get("GEOAC_SRC"),
               os.path.join(HERE, "data", "medquad_abac.npz")]      # default corpus of the bundle
SRC = next((p for p in _CANDIDATES if p and os.path.exists(p)), None)

# Provenance of the vendored transformations (see repro/vendored/*/SOURCE.md).
SOURCES = {
    "transrag": {"repo": "https://github.com/Ameame1/TransRAG", "file": "src/vector2trans.py",
                 "commit": "15ca5f6ed50a4ed9c5a785e6372ef8bbb749e163"},
    "thuillier": {"repo": "https://gitlab.com/uniluxembourg/snt/sedan/paige/access_control_exp",
                  "files": ["security.py", "dim_experiment_split_logged_high_value_encoding.py"],
                  "commit": "b2148db14aa6c31bcc2f0f33d52738c1b48a8f5a"},
    "dcpe": {"pkg": "ironcore-alloy", "mechanism": "scale-and-perturb (DCPE)"},
}


def _clean(x):
    """NaN -> None, for strict JSON."""
    return None if (isinstance(x, float) and np.isnan(x)) else x


def load_witness_embeddings():
    """Clear embeddings (MiniLM, cached) of the witness policy, subsampled to N_SAMPLE."""
    src = load_source(SRC)
    if src["embeddings"] is None:
        raise RuntimeError("The source corpus does not contain cached embeddings.")
    pol = policies_from_meta(src["meta"])
    idx = np.where(pol == WITNESS)[0]
    idx = np.random.default_rng(42).choice(idx, size=min(N_SAMPLE, len(idx)), replace=False)
    return renorm(src["embeddings"][idx].astype(np.float64)), len(np.unique(pol))


# --- The four transformations (verbatim from vendored/) ---------------------

def t_transrag(E):
    """Full vector2Trans, applied to each embedding (d-dim output, normalized)."""
    from vendored.transrag.vector2trans import Vector2Trans, Vector2TransConfig  # torch required
    d = E.shape[1]
    tr = Vector2Trans(Vector2TransConfig(dim=d), secret_key=b"witness-key-32-bytes-padding..!!")
    key = tr.initialize_key("witness")
    return tr.transform(E.astype(np.float32), key)


def _augment_extra_dim(V, n_rights, right_idx):
    """Extra-dimension augmentation via THEIR code (vendored.thuillier.extra_dim.augment_chunk):
    each vector gets one coordinate per slot (= policy ; right_idx = the owned slot, set to the
    large value) + NUMBER_OF_EXTRA_DIMS untargeted dimensions. Looped per vector (their function is
    per-vector). The large value = extra_dim.DEFAULT_LARGE_VAL (env GEOAC_LARGE_VAL, default 1000)."""
    cfg = ExtraDimConfig(n_queries=n_rights, large_value=DEFAULT_LARGE_VAL)
    return np.array([augment_chunk(V[i], cfg, query_index=right_idx) for i in range(len(V))])


def t_thuillier(E, n_rights, right_idx):
    """QR rotation (security.py) then dimension augmentation (extra_dim.augment_chunk) -- their code."""
    R = make_rotation_matrix(E.shape[1], seed=SEED_ROT)
    Vr = rotate_vectors(E.astype(np.float32), R)
    return _augment_extra_dim(Vr, n_rights, right_idx)


def t_fusion(E, n_rights, right_idx):
    """Locked order: vector2Trans FIRST (content obfuscated), augmentation SECOND (their code)."""
    V_tr = t_transrag(E)
    return _augment_extra_dim(V_tr, n_rights, right_idx)


def t_dcpe(E, factor):
    """Real DCPE (IronCore scale-and-perturb). Requires the ironcore_alloy SDK (WSL/Linux)."""
    import asyncio
    import ironcore_alloy as ic

    async def run():
        secret = ic.StandaloneSecret(1, ic.Secret(b"0" * 32))
        cfg = ic.StandaloneConfiguration(ic.StandardSecrets(None, []), {},
                                         {"emb": ic.VectorSecret(factor, ic.RotatableSecret(secret, None))})
        alloy = ic.Standalone(cfg)
        meta = ic.AlloyMetadata.new_simple("t1")
        clairs = {str(i): ic.PlaintextVector(plaintext_vector=E[i].tolist(),
                                             secret_path="emb", derivation_path="doc")
                  for i in range(len(E))}
        res = await alloy.vector().encrypt_batch(clairs, meta)
        return np.array([res.successes[str(i)].encrypted_vector for i in range(len(E))], dtype=np.float64)
    return asyncio.run(run())


def build_variants(E, n_rights):
    """Build (name, V) for the four transformations ; cleanly skip the ones that
    depend on a missing component (torch for Trans-RAG/fusion, ironcore for DCPE)."""
    right_idx = 0                                  # right column of the witness policy
    variants = []

    def add(name, fn):
        try:
            variants.append((name, fn()))
        except Exception as exc:
            print(f"[i] '{name}' skipped ({type(exc).__name__}: {exc}).")

    # No-access-control baseline: the unprotected embeddings (identity). Reconstruction cost here
    # is the effective-rank floor (~300 pairs on MiniLM); it is the first row of the paper table.
    add("No access control", lambda: renorm(E))
    add("Trans-RAG",        lambda: t_transrag(E))
    add("Thuillier",        lambda: t_thuillier(E, n_rights, right_idx))
    add("DCPE (SDK)",       lambda: t_dcpe(E, DPE_FACTOR))
    add("Fusion TR(+)Th",   lambda: t_fusion(E, n_rights, right_idx))
    return variants


def main():
    E, n_pol = load_witness_embeddings()
    d = E.shape[1]
    ncorp = len(E) - NQ
    grid = default_grid(ncorp)
    C_clair, Q_clair = E[:ncorp], E[ncorp:ncorp + NQ]
    clair_top = topk_indices(Q_clair, C_clair, K)              # reference: clear-text ranking
    n_rights = max(n_pol, 1)
    grid = [int(n) for n in grid]

    print(f"# related work top-{K} | d={d}, ncorp={ncorp}, grid->{grid[-1]}, "
          f"n_rights={n_rights}, alpha={DEFAULT_LARGE_VAL:g}, DPE factor={DPE_FACTOR}")
    hdr_rec = "  ".join(f"rec@{t:.2f}" for t in THRESHOLDS)
    print(f"{'construction':<18}{'D':>6}  {hdr_rec}   forge n* (ceiling)")
    rows, curve_rows, results = [], [], {}
    forge_rows, forge_curve_rows = [], []
    for name, V in build_variants(E, n_rights):
        V = np.asarray(V, dtype=np.float64)
        D = V.shape[1]
        # (1) Reconstruction v'->e (confidentiality).
        rec = embedding_recovery.run(V, C_clair, clair_top, ncorp, NQ, grid, K, THRESHOLDS)
        # (2) Forge e->v' (access impersonation): reference = legitimate retrieval of the same
        #     policy (queries transformed with the same key, searched in the store).
        #     No-access-control baseline: forgery is undefined (there is no policy to impersonate).
        if name == "No access control":
            frg = {"curve": [float("nan")] * len(grid), "ceiling": float("nan"), "nstar": None}
        else:
            V_full, Vq = V[:ncorp], V[ncorp:ncorp + NQ]
            legit_topk = topk_indices(Vq, V_full, K)
            frg = policy_impersonation.run(V_full, legit_topk, C_clair, Q_clair, D, grid, K,
                                           threshold=THRESHOLDS[0])

        results[name] = {
            "D": int(D), "grid": grid,
            "recovery": {
                "curve": [_clean(float(v)) for v in rec["curve"]],
                "running_max": [_clean(float(v)) for v in rec["running_max"]],
                "nstar": {f"{t:.2f}": (None if rec["nstar"][t] is None else int(rec["nstar"][t]))
                          for t in THRESHOLDS}},
            "forge": {
                "curve": [_clean(float(v)) for v in frg["curve"]],   # already running-max
                "ceiling": frg["ceiling"], "nstar": frg["nstar"]},
        }
        for t in THRESHOLDS:
            rows.append([name, D, t, rec["nstar"][t]])
        for n, rc, rm in zip(grid, rec["curve"], rec["running_max"]):
            curve_rows.append([name, n, _clean(float(rc)), _clean(float(rm))])
        if name == "No access control":
            forge_rows.append([name, D, "", ""])      # forgery n/a for the unprotected baseline
        else:
            forge_rows.append([name, D, frg["ceiling"], frg["nstar"]])
            for n, fv in zip(grid, frg["curve"]):
                forge_curve_rows.append([name, n, _clean(float(fv))])

        rec_cells = "  ".join(f"{str(rec['nstar'][t]):>7}" for t in THRESHOLDS)
        print(f"{name:<18}{D:>6}  {rec_cells}   {str(frg['nstar']):>7} ({frg['ceiling']:.2f})")

    config = {
        "experiment": "related_work_reconstruction_and_forge",
        "attacks": {"recovery": "embedding_recovery (KPA, v'->e, top-k recovery)",
                    "forge": f"policy_impersonation (KPA, e->v', access impersonation ; n* at absolute threshold {THRESHOLDS[0]})"},
        "dataset": os.path.basename(SRC) if SRC else None,
        "witness_policy": WITNESS, "encoder_dim": d, "n_sample": N_SAMPLE,
        "ncorp": ncorp, "nq": NQ, "k": K, "grid": grid, "thresholds": THRESHOLDS,
        "forge_threshold": THRESHOLDS[0], "alpha_high_value": DEFAULT_LARGE_VAL, "dpe_factor": DPE_FACTOR,
        "n_policies": int(n_pol), "sources": SOURCES,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    write_csv(OUT, ["construction", "D", "seuil", "nstar_topk"], rows)
    write_csv(OUT_CURVE, ["construction", "n", "recovery_topk", "running_max"], curve_rows)
    write_csv(OUT_FORGE, ["construction", "D", "ceiling", "nstar_forge"], forge_rows)
    write_csv(OUT_FORGE_CURVE, ["construction", "n", "forge_recovery"], forge_curve_rows)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"config": config, "results": results}, f, ensure_ascii=False, indent=2)
    for path in (OUT, OUT_CURVE, OUT_FORGE, OUT_FORGE_CURVE, OUT_JSON):
        print(f"[->] {path}")


if __name__ == "__main__":
    main()
