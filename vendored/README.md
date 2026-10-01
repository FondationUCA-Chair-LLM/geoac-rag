# Vendored third-party transformations

This folder contains **verbatim copies** (word for word, with no modification whatsoever) of the published transformations we evaluate. "Vendoring" means copying a third party's code directly into our repository instead of installing it from its source; we do this for two reasons: reproducibility (the exact code under evaluation lives next to ours, even if the upstream repository changes or disappears) and fidelity (a reviewer can verify that we used *their* exact transformation, not a rewrite).

Each source has **its own folder**, with the original files left intact and a `SOURCE.md` file that gives the precise provenance (repository, commit, date, license) and points to the exact part that constitutes the transformation. No line of the original files is modified: all attribution lives in the `SOURCE.md` files, never in their code.

| Folder | Source | What it provides |
|---|---|---|
| `transrag/` | Trans-RAG (Liu et al., DASFAA 2026) | the full `vector2Trans` transformation (rotation + blinding + `tanh` + permutation) |
| `thuillier/` | Key-Parametrized Embeddings (Thuillier et al., COMPSAC/STPSA 2026) | orthogonal rotation + dimension augmentation (high-value per-right encoding) |
| `dcpe/` | DCPE via IronCore Cloaked AI | distance-preserving encryption (scale-and-perturb) - **not vendored** (SDK installed, see its `SOURCE.md`) |

Read the table above as follows: the first two folders contain source code copied as-is, whereas the third contains only a `SOURCE.md`, because DCPE is provided by a third-party library that we install rather than by a file that we copy.

**Licensing note, important.** The Trans-RAG and Thuillier repositories are publicly visible but **carry no license file**, which by default means "all rights reserved". We use them here **locally, for evaluation and reproduction, with citation** - standard research use. IronCore (DCPE), by contrast, is under an explicit AGPL v3+ license and is not copied but installed via its package.
