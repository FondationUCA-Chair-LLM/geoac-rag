# -*- coding: utf-8 -*-
"""
Corpus loading, per-model encoding, and caching of embeddings + ABAC metadata.

The source corpus (`source_npz`) provides the TEXTS and the metadata (doc_types, projects,
regions, parent_doc_ids). Each model in the config encodes these same texts -> embeddings of
model-specific dimension `d` (MiniLM 384, mpnet 768, ...). We cache embeddings + metadata so that
both the attacks AND the evaluation (recall, separation) start from the same documents.
"""
import numpy as np
from .io import renorm

META_KEYS = ["doc_types", "projects", "regions", "parent_doc_ids"]


def policy_of(doc_type, project, region):
    """ABAC policy identifier of a chunk, derived from its metadata."""
    if doc_type == "clinical_trial":
        return f"clinical_trial:{project}"
    if doc_type == "hr_record":
        return f"hr_record:{region}"
    return str(doc_type)


def policies_from_meta(meta):
    """ABAC policy of each document in the corpus, derived from its metadata."""
    doc_types, projects, regions = meta["doc_types"], meta["projects"], meta["regions"]
    return np.array([policy_of(doc_types[i], projects[i], regions[i]) for i in range(len(doc_types))])


def load_source(path):
    """Source corpus: texts + ABAC metadata (+ precomputed embeddings if present)."""
    d = np.load(path, allow_pickle=True)
    meta = {k: d[k] for k in META_KEYS}
    return {"texts": d["texts"], "meta": meta,
            "embeddings": d["embeddings"] if "embeddings" in d.files else None}


def encode_corpus(model_name, texts, batch_size=128):
    """Encode a list of texts with a sentence-transformers model -> normalized embeddings."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    E = model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                     show_progress_bar=True, convert_to_numpy=True)
    return E.astype(np.float64)


def load_cache(path):
    """Reload a cache produced by step 01 -> (normalized E, meta)."""
    d = np.load(path, allow_pickle=True)
    E = renorm(d["embeddings"].astype(np.float64))
    meta = {k: d[k] for k in META_KEYS}
    return E, meta
