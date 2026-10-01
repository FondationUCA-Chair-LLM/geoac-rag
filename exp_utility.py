# -*- coding: utf-8 -*-
"""Retrieval utility on real IR benchmarks (MS MARCO + BEIR), with true relevance judgments.

Single-policy "pure utility" test: the query AND every passage receive the SAME transformation
(one policy p0); we rank by cosine and score against each dataset's qrels. This measures only
whether a transformation DISTORTS the geometry enough to hurt search -- there is no access control
here (isolation is measured separately on the policy corpus). We report:
  - clear      : the unprotected reference (the retrieval quality the transforms must preserve);
  - Trans-RAG  : rotation + blinding noise + nonlinearity, applied per vector;
  - DCPE (SDK) : scale-and-perturb, applied per vector.
The key-parametrized augmentation and the fusion are multi-policy separation devices (a large
constant anchor coordinate); on a single policy that coordinate is shared by every vector and,
under cosine, dominates the norm -- the degenerate "ported" regime characterized by the
alpha x metric study. They are evaluated for isolation and for the attacks, not for single-policy
retrieval utility, so they are omitted here.

Datasets (HuggingFace): MS MARCO v2.1 (validation subset) and BEIR NFCorpus / SciFact / FiQA (test).
Output: results/utility_retrieval.csv
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config  # noqa: E402
from geoac.io import renorm  # noqa: E402
from geoac.embeddings import encode_corpus  # noqa: E402

MSMARCO_EXAMPLES = int(os.environ.get("GEOAC_MSMARCO_EXAMPLES", "700"))  # dedup -> ~450 queries
DPE_FACTOR = float(os.environ.get("GEOAC_DPE_FACTOR", "0.1"))


# --- dataset loaders (return: queries[list[str]], corpus[list[str]], rel_sets[list[set[int]]]) ---
def load_msmarco(k):
    from datasets import load_dataset
    ds = load_dataset("microsoft/ms_marco", "v2.1", split="validation").select(range(k))
    corpus, idx_of, queries, rel = [], {}, [], []
    for ex in ds:
        texts, sel = ex["passages"]["passage_text"], ex["passages"]["is_selected"]
        if sum(sel) == 0:
            continue
        r = set()
        for t, s in zip(texts, sel):
            if t not in idx_of:
                idx_of[t] = len(corpus); corpus.append(t)
            if s == 1:
                r.add(idx_of[t])
        queries.append(ex["query"]); rel.append(r)
    return queries, corpus, rel


def load_beir(name):
    """Load a BEIR collection from HuggingFace: corpus, queries, and (test) qrels."""
    from datasets import load_dataset
    corpus_ds = load_dataset(f"BeIR/{name}", "corpus")["corpus"]
    query_ds = load_dataset(f"BeIR/{name}", "queries")["queries"]
    qrels_all = load_dataset(f"BeIR/{name}-qrels")
    split = "test" if "test" in qrels_all else list(qrels_all.keys())[0]
    qrels = qrels_all[split]

    cidx = {str(cid): i for i, cid in enumerate(corpus_ds["_id"])}
    corpus = [(str(t) + " " + str(x)).strip() for t, x in zip(corpus_ds["title"], corpus_ds["text"])]
    qtext = {str(qid): t for qid, t in zip(query_ds["_id"], query_ds["text"])}

    rel_by_q = {}
    for row in qrels:
        if int(row["score"]) <= 0:
            continue
        c = str(row["corpus-id"])
        if c in cidx:
            rel_by_q.setdefault(str(row["query-id"]), set()).add(cidx[c])
    queries, rel = [], []
    for q, r in rel_by_q.items():
        if q in qtext and r:
            queries.append(qtext[q]); rel.append(r)
    return queries, corpus, rel


# --- metric: recall@10 and nDCG@10 against the ground-truth relevance ---------
def eval_metrics(Q, C, rel_sets, k=10):
    sims = Q @ C.T
    kk = min(k, C.shape[0])                       # guard tiny corpora
    R, N, n = 0.0, 0.0, len(rel_sets)
    for i, rel in enumerate(rel_sets):
        top = np.argpartition(-sims[i], kk - 1)[:kk]
        top = top[np.argsort(-sims[i][top])]
        nrel = len(rel)
        hits = sum(1 for t in top if t in rel)
        R += hits / min(nrel, k)
        dcg = sum(1.0 / np.log2(rank + 2) for rank, t in enumerate(top) if t in rel)
        idcg = sum(1.0 / np.log2(rank + 2) for rank in range(min(nrel, k)))
        N += dcg / idcg if idcg > 0 else 0.0
    return R / n, N / n


# --- single-policy transforms (verbatim mechanisms, one shared key) -----------
def tf_transrag(E):
    from vendored.transrag.vector2trans import Vector2Trans, Vector2TransConfig
    tr = Vector2Trans(Vector2TransConfig(dim=E.shape[1]), secret_key=b"utility-key-32-bytes-padding..!!")
    key = tr.initialize_key("p0")
    return renorm(np.asarray(tr.transform(E.astype(np.float32), key), dtype=np.float64))


def tf_dcpe(E):
    import asyncio
    import ironcore_alloy as ic

    async def run():
        secret = ic.StandaloneSecret(1, ic.Secret(b"0" * 32))
        cfg = ic.StandaloneConfiguration(ic.StandardSecrets(None, []), {},
                                         {"emb": ic.VectorSecret(DPE_FACTOR, ic.RotatableSecret(secret, None))})
        alloy = ic.Standalone(cfg)
        meta = ic.AlloyMetadata.new_simple("t1")
        clairs = {str(i): ic.PlaintextVector(plaintext_vector=E[i].tolist(),
                                             secret_path="emb", derivation_path="doc")
                  for i in range(len(E))}
        res = await alloy.vector().encrypt_batch(clairs, meta)
        return np.array([res.successes[str(i)].encrypted_vector for i in range(len(E))], dtype=np.float64)
    return renorm(asyncio.run(run()))


TRANSFORMS = [("clear", None), ("Trans-RAG", tf_transrag), ("DCPE (SDK)", tf_dcpe)]

DATASETS = [
    ("MS MARCO", lambda: load_msmarco(MSMARCO_EXAMPLES)),
    ("BEIR NFCorpus", lambda: load_beir("nfcorpus")),
    ("BEIR SciFact", lambda: load_beir("scifact")),
    ("BEIR FiQA", lambda: load_beir("fiqa")),
]


def main():
    rows = []
    for dname, loader in DATASETS:
        try:
            queries, corpus, rel = loader()
        except Exception as exc:
            print(f"[i] {dname} skipped ({type(exc).__name__}: {exc})."); continue
        print(f"\n{dname}: {len(queries)} queries, {len(corpus)} passages", flush=True)
        for enc in config.ENCODERS:
            name = enc["name"]
            try:
                Qc = renorm(encode_corpus(name, queries))
                Cc = renorm(encode_corpus(name, corpus))
            except Exception as exc:
                print(f"  [i] {name} skipped ({type(exc).__name__})."); continue
            d = Cc.shape[1]
            for tname, fn in TRANSFORMS:
                try:
                    Q = Qc if fn is None else fn(Qc)
                    C = Cc if fn is None else fn(Cc)
                    r10, n10 = eval_metrics(Q, C, rel)
                    rows.append([dname, name, d, tname, f"{r10:.4f}", f"{n10:.4f}", len(queries), len(corpus)])
                    print(f"  {name:<40} {tname:<12} R@10={r10:.3f}  nDCG@10={n10:.3f}", flush=True)
                except Exception as exc:
                    print(f"  {name} {tname} skipped ({type(exc).__name__}: {exc}).")

    outdir = os.path.join(HERE, "results")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "utility_retrieval.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "encoder", "d", "construction", "recall_at_10", "ndcg_at_10",
                    "n_queries", "n_passages"])
        w.writerows(rows)
    print(f"\n[->] {out}")


if __name__ == "__main__":
    main()
