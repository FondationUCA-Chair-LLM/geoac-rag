# -*- coding: utf-8 -*-
"""Step 1 - encode the corpus with each encoder listed in config.py.

For each encoder, produces a cache data/embeddings_<name>_d<d>.npz holding the texts,
the ABAC metadata and the normalized embeddings. Idempotent: an existing cache is
reused (rerun with --force to re-encode). The 'precomputed' MiniLM encoder reuses
the embeddings already in the source corpus directly (no re-encoding).

Usage: python build_embeddings.py [--force]
"""
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config
from geoac.embeddings import load_source, encode_corpus, policies_from_meta, META_KEYS
from geoac.io import ensure_dir, renorm


def _safe(name):
    return name.replace("/", "__")


def _subsample(src, cap, seed=42):
    """Cap the corpus at `cap` documents per policy (deterministic sampling)."""
    pol = policies_from_meta(src["meta"])
    rng = np.random.default_rng(seed)
    keep = []
    for p in sorted(set(pol.tolist())):
        idx = np.where(pol == p)[0]
        keep.append(rng.choice(idx, size=min(cap, len(idx)), replace=False))
    keep = np.sort(np.concatenate(keep))
    meta = {k: src["meta"][k][keep] for k in META_KEYS}
    emb = src["embeddings"][keep] if src["embeddings"] is not None else None
    return {"texts": src["texts"][keep], "meta": meta, "embeddings": emb}


def _save_cache(path, src, E):
    np.savez_compressed(path, texts=src["texts"], embeddings=E.astype(np.float32),
                        **{k: src["meta"][k] for k in META_KEYS})


def build_all(force=False):
    """Build (or reuse) the cache for each encoder; returns [{name, path, d}]."""
    data_dir = ensure_dir(os.path.join(HERE, "data"))
    src = load_source(os.path.join(HERE, config.SOURCE_NPZ))
    if config.MAX_DOCS_PER_POLICY:
        src = _subsample(src, config.MAX_DOCS_PER_POLICY)
    print(f"[corpus] {len(src['texts'])} documents", flush=True)

    out = []
    for spec in config.ENCODERS:
        name, safe = spec["name"], _safe(spec["name"])
        # MiniLM 'precomputed' + full corpus: point straight at the source corpus.
        if spec.get("precomputed") and config.MAX_DOCS_PER_POLICY is None:
            if src["embeddings"] is None:
                print(f"[skip] {name} : precomputed requested but no embeddings in the corpus")
                continue
            d = src["embeddings"].shape[1]
            out.append({"name": name, "path": os.path.join(HERE, config.SOURCE_NPZ), "d": int(d)})
            print(f"[ok]  {name:<40} d={d}  (source corpus, precomputed)", flush=True)
            continue

        existing = glob.glob(os.path.join(data_dir, f"embeddings_{safe}_d*.npz"))
        if existing and not force:
            path = existing[0]
            d = int(path.split("_d")[-1].split(".npz")[0])
            out.append({"name": name, "path": path, "d": d})
            print(f"[ok]  {name:<40} d={d}  (existing cache)", flush=True)
            continue

        t = time.time()
        if spec.get("precomputed"):
            E = renorm(src["embeddings"].astype(np.float64)); note = "precomputed"
        else:
            print(f"[..]  encoding {name} ...", flush=True)
            E = encode_corpus(name, src["texts"], batch_size=config.ENCODE_BATCH); note = "encoded"
        d = E.shape[1]
        path = os.path.join(data_dir, f"embeddings_{safe}_d{d}.npz")
        _save_cache(path, src, E)
        out.append({"name": name, "path": path, "d": int(d)})
        print(f"[ok]  {name:<40} d={d}  ({note}, {time.time()-t:.0f}s)", flush=True)
    return out


if __name__ == "__main__":
    build_all(force="--force" in sys.argv)
