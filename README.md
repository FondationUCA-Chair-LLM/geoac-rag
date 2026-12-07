# GeoAC-RAG: security evaluation of search-preserving geometric access control for RAG

Companion repository of the paper **Isolation Is Not Confidentiality: Security Boundaries of
Geometric Access Control in RAG** (submitted to **ACNS 2027**). It evaluates, across several encoders of different
dimensions, four published search-preserving transformations (Trans-RAG, the key-parametrized
dimension augmentation, DCPE, and their fusion) against two attacks based on aligned pairs, and
measures policy isolation and policy-membership exposure. The reference results that produced the
tables of the paper are in `results_reference/`, and the complete derivations of Section 4 are in
`docs/derivations.pdf`. Archived on Zenodo: DOI to be added.

## Authors

Steve Nouyep, Maxime Puys, and Sébastien Salva —
Université Clermont Auvergne, CNRS, Clermont Auvergne INP, LIMOS,
63000 Clermont-Ferrand, France.

## Funding

This work is supported by the Industrial Chair on Reliable and Confident
Use of LLMs and by the MIAI Cluster, France 2030 (ANR-23-IACL-0006).

## Citation

```
S. Nouyep, M. Puys, and S. Salva. Isolation Is Not Confidentiality: Security Boundaries of
Geometric Access Control in RAG. Submitted to ACNS 2027 (under review).
```

## Contents and usage

This repository is **self-contained**: it holds exactly what is needed to evaluate, across several
encoders of different dimensions, the security of four search-preserving transformations, and to
produce the result files. We apply **published transformations, taken verbatim**, to our embeddings,
then measure two attacks based on aligned pairs of original embeddings and protected representations
(the curious user of the paper).

## What is evaluated

Four transformations, each used in full (see `vendored/*/SOURCE.md` for provenance and the exact
commits):

| Transformation | Mechanism | Source |
|---|---|---|
| Trans-RAG | full `vector2Trans` (permutation, blinding, `tanh`, rotation, …) | `vendored/transrag/` |
| Key-parametrized augmentation (Thuillier et al.) | shared QR rotation + dimension augmentation (anchor α=1000) | `vendored/thuillier/` |
| DCPE | scale-and-perturb encryption (IronCore SDK) | `vendored/dcpe/` (package `ironcore-alloy`) |
| Fusion (TR⊕aug.) | `vector2Trans` then augmentation (order locked) | composition of the two |

Two attacks are measured for each:
- **Reconstruction** `v'→e` (representation confidentiality): the cost `n*` to reconstruct the original
  embedding, measured by top-10 overlap.
- **Query forgery** `e→v'_q` (query forgery resistance): the cost `n*` to forge a query accepted under a
  policy the user is not authorized for.

For both attacks, `n*` is the smallest pair budget at which the top-10 overlap (running max) reaches the
absolute threshold 0.8, as defined in the paper.

Plus three additional properties: **policy isolation** (QVR/UCR), same-policy **recall@10**,
and **policy-membership hiding** (the ARI of an unsupervised clustering of the stored protected
representations against the true partition into policies, which measures whether the provider of the
vector database can re-identify the policy).

Finally, the weight of the two adversarial assumptions behind the paired attacks is measured
(`exp_assumptions.py`): (E1) both attacks repeated with aligned pairs of the **adversary's own
policy only**, i.e. without collusion, and (E2) the forged query submitted **through the trusted
server**, which applies the adversary's own transformation before searching the shared
multi-policy store, instead of directly to the vector database.

## Why several encoders

The central point is to show that **reconstruction cost does not grow with the encoder dimension**
(it is bounded by the embeddings' low effective rank), whereas **forgery cost does grow with it**.
This can only be shown by **varying the encoder dimension**. The encoders are
defined in `config.py` (default: MiniLM 384, MPNet 768, GTE-large 1024). Add more to cover further
dimensions.

## Running (a Linux GPU server)

```bash
bash run_all.sh
```

This creates a venv, installs the dependencies (`requirements.txt`), then runs the following in
sequence: each encoder encodes the corpus; the attacks (reconstruction and query forgery), isolation/recall,
membership (ARI) and the adversarial-assumptions measurements run per encoder; and finally the results are
aggregated. Encoding uses the GPU if one is available (via `sentence-transformers`).
`requirements.lock.txt` lists the exact package versions (Python 3.12.3) of the reference results.

Option: `bash run_all.sh --force-embeddings` to re-encode even if a cache exists.

## Results produced (in `results/`)

- `results/<encoder>_d<d>/` - per encoder:
  - `related_work_frontier.csv` / `.json` - reconstruction: `n*` + config + provenance + curves;
  - `related_work_frontier_curve.csv`, `related_work_forge.csv`, `related_work_forge_curve.csv`;
  - `related_work_isolation.csv` / `.json` - QVR/UCR/recall (mean ± standard deviation, per seed);
  - `related_work_membership.csv` / `.json` - ARI/NMI of a clustering of the stored protected
    representations against the true partition into policies (unprotected baseline + each transformation);
  - `related_work_alpha_metric.csv` - sensitivity of the extra-dimension augmentation to the large
    value α and to the metric: α=1000/cosine (paper) and α=1e9/l2 (code) both preserve recall, but
    α=1e9 applied to a **cosine** store collapses it (an l2-vs-cosine metric interaction);
  - `related_work_policy_utility.csv` - authorized recall@10 (relevance = the other chunks of the
    same source document): unfiltered vs oracle pre-filter vs geometric, i.e. how much policy
    isolation restores retrieval utility;
  - `related_work_assumptions.csv` / `_curve.csv` / `.json` - E1: `n*` and overlap ceiling of
    reconstruction and forgery with pairs of the target policy (collusion) and with pairs of the
    adversary's own policy only (no collusion);
  - `related_work_interface.csv` - E2: fraction of target-policy chunks and overlap with the
    legitimate target top-10 when the forged query is submitted directly, through the interface as a
    clear query, or through the interface as the forged vector (rejected by dimension for the
    augmented mechanisms), with the chance level (share of the target in the store);
  - `fig_attacks.{pdf,png}` - 2 panels (reconstruction | query forgery), if matplotlib is present.
- `results/summary_nstar_vs_d.csv` / `.json` - **the key table**: the `n*` of each transformation for
  every encoder dimension (one row per encoder × transformation).
- `results/summary_assumptions.csv` - E1 and E2 merged over encoders (one row per encoder ×
  transformation).
- `results/effective_rank.csv` - participation ratio and number of directions at 90% variance per
  encoder (why reconstruction cost does not grow with the encoder dimension).
- `results/utility_retrieval.csv` - retrieval quality (Recall@10, nDCG@10) on MS MARCO and BEIR
  (NFCorpus, SciFact, FiQA), for the unprotected reference and the per-vector transforms, showing that
  the transformations preserve retrieval on standard benchmarks with real relevance judgments.
- `results/fig_nstar_vs_d.{pdf,png}` - `n*` as a function of `d`, with the `n = d` reference.

## Reference results (`results_reference/`)

`results_reference/` holds the result files produced on our evaluation server (Ubuntu 24.04, Intel Xeon
Gold 5416S, NVIDIA L40) with the three encoders of `config.py`. They are the source of the tables and
figures of the paper: `summary_nstar_vs_d.csv` gives, per encoder and transformation, the reconstruction
and query-forgery costs `n*`, the ceilings, QVR/UCR, recall and ARI; `effective_rank.csv` and
`utility_retrieval.csv` give the effective-rank and retrieval-utility numbers; each `<encoder>_d<d>/`
folder holds the full curves and configuration (including the provenance of the vendored code).
Re-running `run_all.sh` writes to `results/` and leaves this folder untouched, so the two can be
compared. Only the DCPE row is not bit-reproducible: the IronCore SDK draws its perturbation afresh at
each run, which moves its curves by about 0.01 without changing the reported `n*`.

## Supplementary derivations (`docs/derivations.pdf`)

`docs/derivations.pdf` (source `docs/derivations.tex`) gives every step of the derivations of
Section 4 of the paper: the assumptions, the three lemmas and the proposition behind the isolation
condition M² > 2 (with its tightness and the shared-rotation case), the probabilistic separation
obtained without an anchor, and what the least-squares estimator recovers from aligned pairs
(reconstruction error ‖(I − P_S) e‖, and the fact that reconstruction and query forgery induce the
same ranking in the linear noise-free case).

## Retrieving the results

Everything is under `results/`. From your machine:

```bash
scp -r <user>@<host>:/path/to/geoac-rag-repro/results ./results_eval
```

The CSV/JSON files are enough to replay the figures locally (`python fig_attacks.py`,
`python fig_nstar_vs_d.py`).

## Notes

- **Corpus.** `data/medquad_abac.npz` is built from MedQuAD (Ben Abacha and Demner-Fushman, 2019;
  Hugging Face `lavita/MedQuAD`, CC BY 4.0): 54,269 chunks, each given synthetic access-control
  attributes (document type, project, region) from which the policies are derived.
- **DCPE** requires the `ironcore-alloy` SDK, which is available only on **Linux/macOS** (there is no
  Windows wheel). On the Linux server it installs and DCPE is included automatically; elsewhere the
  DCPE row is **skipped cleanly** and the other three transformations still run.
- The key-parametrized augmentation's anchor is taken at **α = 1000 (the paper's value)**. The code's `1e9` default breaks
  recall in floating point; it is overridable via `GEOAC_LARGE_VAL`.
- Reproducibility: each `*.json` embeds the config (dataset, dimension, grid, seeds, thresholds, DPE
  factor) and the **provenance** of the transformations (repositories + commits).
- Everything is deterministic at a fixed seed, except GPU encoding (the numerical variation is
  negligible).

## Structure

```
geoac-rag-repro/
├── run_all.sh            # entry point (venv + install + run)
├── run.py                # orchestrator: embeddings -> attacks -> aggregation -> figures
├── build_embeddings.py   # encodes the corpus with each encoder (config.py)
├── config.py             # list of encoders + parameters
├── exp_frontier.py       # reconstruction + query forgery (one run per encoder)
├── exp_isolation.py      # isolation + recall
├── exp_membership.py     # policy-membership hiding (clustering, ARI/NMI)
├── exp_assumptions.py    # weight of the adversarial assumptions (no collusion; through the interface)
├── fig_attacks.py        # 2-panel figure per encoder (optional)
├── fig_nstar_vs_d.py     # n* vs dimension figure (optional)
├── requirements.txt
├── requirements.lock.txt # exact versions of the reference results (Python 3.12.3)
├── CITATION.cff          # citation metadata (authors, ORCID, paper)
├── LICENSE               # MIT for our code; vendored/ keeps its own terms
├── geoac/                # io + embeddings (minimal version)
├── attacks/              # attack harness based on aligned pairs (reconstruction + query forgery)
├── vendored/             # third-party transformations, verbatim (+ SOURCE.md, commits)
├── data/medquad_abac.npz # source corpus (texts + ABAC metadata)
├── docs/                 # supplementary derivations (derivations.pdf + .tex)
├── results_reference/    # result files from our evaluation server (source of the paper's tables)
└── results/              # (filled by run.py)
```
