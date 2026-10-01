# Provenance - Trans-RAG

## Source
- **Repository**: https://github.com/Ameame1/TransRAG
- **File**: `src/vector2trans.py` (branch `main`)
- **Commit**: `15ca5f6ed50a4ed9c5a785e6372ef8bbb749e163`
- **Size**: 15,024 bytes - **verbatim** copy, no modification
- **Retrieved on**: 2026-09-19

## Paper
Y. Liu, K. Peng, W. Zhang, F. Yuan, C. Cao, W. Lu, Y. Liu, "Trans-RAG: Query-Centric
Vector Transformation for Secure Cross-Organizational Retrieval", DASFAA 2026
(arXiv:2604.09541; doi 10.1007/978-981-92-0372-7_35).

## License
There is no license file in the upstream repository, so "all rights reserved" applies by default.
The copy is kept **locally**, for evaluation and reproduction, with citation.

## The transformation (what interests us)
The file is **self-contained** (its imports are the standard library plus `numpy`, `torch`, and
`scipy`). It defines the full `vector2Trans` transformation:

- the class `TransRAGTransformation`, configured by `Vector2TransConfig`
  (`stages=3`, `beta=0.1`, `alpha=0.05`, `use_permutation=True`, `use_blinding=True`);
- each stage runs in sequence: a key-derived permutation, then *blinding* (noise), then an offset,
  then the nonlinearity `tanh(βx)/β`, then an orthogonal rotation (QR) with offsets, then *blinding*,
  then the inverse permutation; finally a closing L2 normalization.

We take **the whole** chain (not only the rotation), at the default parameters above, as the target
of the paired-key attack (KPA) in our protocol.

## Files not taken
The repository also contains `core.py`, `keys.py`, `keyring.py`, and `diagnostics.py`
(orchestration and diagnostics). `vector2trans.py` does not depend on them to transform a vector, so
they are not needed here.
