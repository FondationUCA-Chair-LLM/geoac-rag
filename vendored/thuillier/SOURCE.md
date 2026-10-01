# Provenance - Thuillier et al. (Key-Parametrized Embeddings)

## Source
- **Repository**: https://gitlab.com/uniluxembourg/snt/sedan/paige/access_control_exp
- **Branch**: `master`
- **Commit**: `b2148db14aa6c31bcc2f0f33d52738c1b48a8f5a`
- **Retrieved on**: 2026-09-19 - **verbatim** copies, no modification

Files shipped here (minimal, used at runtime):

| File | Role |
|---|---|
| `security.py` (2,438 B, verbatim) | primitives: orthogonal rotation (`make_rotation_matrix`, `rotate_vectors`) |
| `extra_dim.py` | the augmentation functions extracted verbatim (see "Extraction" below) |

The augmentation originates from `dim_experiment_split_logged_high_value_encoding.py`
(54,966 B) in the upstream repository at the commit above. We do **not** ship that large
experiment script, nor `rotation_experiment.py` (28,248 B) or `config.py` (915 B): they are a
full ChromaDB/RAGBench pipeline that is unused here. They can be fetched from the repository at
the pinned commit to verify the extraction.

## Paper
T. Thuillier, L. Lavaur, J. François, R. State, W. Ferguson, "Key-Parametrized
Embeddings for Access Control in Retrieval-Augmented Generation", IEEE COMPSAC
Workshops (STPSA), 2026 (doi 10.1109/COMPSAC69091.2026.00386).

## License
There is no license file in the upstream repository, so "all rights reserved" applies by default.
Copies are kept **locally**, for evaluation and reproduction, with citation.

## The transformation (what interests us)
Two mechanisms, meant to be combined:

1. **Orthogonal rotation** - `security.py`, `make_rotation_matrix(dim, seed)`
   (a deterministic orthogonal matrix via QR decomposition) and `rotate_vectors`.
   The same rotation is applied to documents and to queries.

2. **Dimension augmentation (high-value per-right encoding)** - in
   `dim_experiment_split_logged_high_value_encoding.py`: `augment_chunk` (line 300)
   and `augment_query` (line 347) add one coordinate per right and set the coordinate for the
   held right to the constant `DEFAULT_LARGE_VAL` (line 99). The
   `NORMALIZE_BEFORE_ADDING_EXTRA_DIMS` flag normalizes the base vector before the addition.

### Fidelity detail to flag in the paper
The **code** hard-codes `DEFAULT_LARGE_VAL = 1e9` (the `cfg.large_value` line is commented out),
with the `l2` metric (`DISTANCE_METRIC="l2"`), whereas the **paper's text** speaks of `α = 1000` with
ChromaDB in **cosine**. This `1e9` value is **calibrated for l2**: in l2 the slot coordinate cancels
when the query and the chunk share the slot (so the distance reduces to the content) and blows up
otherwise, giving perfect separation without breaking the content. In **cosine** (our protocol),
renormalization lets `1e9` dominate and **crushes recall** (a content magnitude of ~1 is drowned
under ~1e18). We therefore take `1000` (the paper's value, cosine) **by default**, with `1e9`
**configurable** via `GEOAC_LARGE_VAL`. This metric interaction (l2 vs cosine) is a point to flag in
the paper.

## Extraction for execution: `extra_dim.py`
The file `dim_experiment_split_logged_high_value_encoding.py` is **not importable** in the bundle: it
imports `chromadb`, `config` (which collides with our `config.py`), `ingestion_pipeline`,
`query_pipeline`, and `plot_PCA`, and it creates directories and reads RAGBench ground-truth (GT)
files at load time. We therefore **extracted verbatim** their augmentation functions -
`ExtraDimConfig`, `augment_chunk`, `augment_query`, `_l2_norm` and their constants
(`NUMBER_OF_EXTRA_DIMS=4`, `NORMALIZE_BEFORE_ADDING_EXTRA_DIMS=False`,
`DEFAULT_LARGE_VAL_UNTARGETED=100`) - into `extra_dim.py`, without those imports or any side effects.
**The function bodies are unchanged**; the only adaptation is that `DEFAULT_LARGE_VAL` is read from
`GEOAC_LARGE_VAL` (default 1000, see above). `exp_frontier.py` and `exp_isolation.py` call these
functions (with *slot = policy*), and `exp_membership.py` inherits the same registry. The large
original files are not shipped (see the note above); they remain available in the upstream
repository at the pinned commit for anyone wishing to verify the extraction.
