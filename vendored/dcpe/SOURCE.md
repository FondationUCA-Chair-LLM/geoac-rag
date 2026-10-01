# Provenance - DCPE (via IronCore Cloaked AI)

## No copied code
DCPE (distance-preserving encryption) is **not vendored**: unlike the other two, it is not a file
that we copy but a **third-party library that we install**. This folder therefore contains only this
provenance note.

## Source
- **Repository**: https://github.com/IronCoreLabs/ironcore-alloy
- **Docs**: https://ironcorelabs.com/docs/cloaked-ai/ ("how it works" page)
- **Package**: PyPI `ironcore-alloy` (version 0.16.0), written in Rust, with Python bindings
  (`pip install ironcore-alloy`, Python ≥ 3.10)
- **License**: AGPL v3+ (an explicit license, unlike Trans-RAG and Thuillier)
- **Platform**: no Windows binary - run via **WSL / Linux**

## Paper
DCPE = G. Fuchsbauer, R. Ghosal, N. Hauke, A. O'Neill, "Approximate
Distance-Comparison-Preserving Symmetric Encryption", SCN 2022 (ePrint 2021/1666).
IronCore Cloaked AI is its reference practical implementation (and cites the paper).

## The mechanism (what interests us)
"Scale-and-perturb" encryption: (1) scaling by a secret factor; (2) perturbation by bounded
pseudo-random noise (the "approximation factor" sets the amplitude); (3) deterministic permutation
of the coordinates. Distance comparison is preserved, which enables similarity search over encrypted
vectors.

The API to encrypt a vector is `await sdk.vector().encrypt(PlaintextVector(...),
AlloyMetadata(...))`, configured by `StandaloneConfiguration` + secrets (`StandaloneSecret`,
`VectorSecret`).

## Pitfall to avoid
`https://github.com/ali-vilab/DCPE` carries the same acronym but concerns image editing: it is
**completely unrelated** to the cryptographic DCPE.
