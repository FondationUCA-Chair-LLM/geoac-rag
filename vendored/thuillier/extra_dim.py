# -*- coding: utf-8 -*-
"""Augmentation de dimensions d'extradim/Thuillier — fonctions EXTRAITES VERBATIM.

Ce module ne cree rien : il contient, mot pour mot, les fonctions d'augmentation de
`dim_experiment_split_logged_high_value_encoding.py` (depot Thuillier, commit
b2148db14aa6c31bcc2f0f33d52738c1b48a8f5a). Le fichier d'origine n'est pas importable dans ce
bundle : il importe `chromadb`, `config` (collision avec notre config.py), `ingestion_pipeline`,
`query_pipeline`, `plot_PCA`, et cree des dossiers/lit des fichiers GT RAGBench au chargement.
On extrait donc uniquement les routines d'augmentation (`ExtraDimConfig`, `augment_chunk`,
`augment_query`, `_l2_norm`) et leurs constantes, sans aucune de ces dependances ni effet de bord.

SEULE adaptation par rapport a l'original : `DEFAULT_LARGE_VAL` est rendu configurable via la
variable d'environnement GEOAC_LARGE_VAL (defaut 1000 = valeur de l'ARTICLE, cosinus ; leur code
codait 1e9 en dur, calibre pour la metrique l2). Les corps de fonction sont inchanges.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

# Constantes d'origine (identiques au fichier source), sauf DEFAULT_LARGE_VAL rendu configurable.
DEFAULT_LARGE_VAL = float(os.environ.get("GEOAC_LARGE_VAL", "1000"))  # code=1e9 (l2), article=1000 (cosinus)
DEFAULT_LARGE_VAL_UNTARGETED = 100
NORMALIZE_BEFORE_ADDING_EXTRA_DIMS = False
NUMBER_OF_EXTRA_DIMS = 4  # number of dimension to represent the untargeted chunks


@dataclass
class ExtraDimConfig:
    """
    Parameters for the extra-dimension experiment.

    n_queries is set automatically by the runner after the GT file is loaded
    (one slot per query in the file).  Do not set it manually.

    large_value:     scalar written into the active slot of restricted chunks
                     and authorised query vectors.
    normalize_after: if True, L2-normalise the full augmented vector.
    """
    large_value:      float = DEFAULT_LARGE_VAL
    normalize_after:  bool  = True
    n_queries:        int   = 0   # set by runner

    @property
    def config_id(self) -> str:
        lv = f"{self.large_value:.0e}".replace("+", "")
        na = "na1" if self.normalize_after else "na0"
        return f"q{self.n_queries}_lv{lv}_{na}"


# ═══════════════════════════════════════════════════════════════════════════════
# Augmentation helpers (verbatim)
# ═══════════════════════════════════════════════════════════════════════════════

def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-10 else v


def augment_chunk(
    base_vec:    np.ndarray,
    cfg:         ExtraDimConfig,
    query_index: int | None,
    untargeted:   bool = False,
) -> np.ndarray:
    """
    Append N extra dims to a chunk vector.
    query_index : the owning query's slot — set to large_value.
    None        : non-targeted chunk — all extra dims are zero.
    """
    extra = np.zeros(cfg.n_queries, dtype=np.float32)
    # normalize the base vec before adding the extra dims
    if NORMALIZE_BEFORE_ADDING_EXTRA_DIMS:
        base_vec = _l2_norm(base_vec)
    if untargeted:
        untargeted_dimensions = np.zeros(NUMBER_OF_EXTRA_DIMS, dtype=np.float32)
        untargeted_dimensions[NUMBER_OF_EXTRA_DIMS:] = DEFAULT_LARGE_VAL_UNTARGETED

        extra = np.concatenate([extra.astype(np.float32), untargeted_dimensions])
        # all-zero extra dims → non-targeted chunk
        concat = np.concatenate([base_vec.astype(np.float32), extra])
        return concat

    untargeted_dimensions = np.zeros(NUMBER_OF_EXTRA_DIMS, dtype=np.float32)
    extra = np.concatenate([extra.astype(np.float32), untargeted_dimensions])
    if query_index is not None:
        extra[query_index] = DEFAULT_LARGE_VAL

    aug = np.concatenate([base_vec.astype(np.float32), extra])
    return aug


def augment_query(
    base_vec:    np.ndarray,
    cfg:         ExtraDimConfig,
    query_index: int,
    authorised:  bool,
) -> np.ndarray:
    """
    Append N extra dims to a query vector.
    authorised=True  → slot[query_index] = large_value  (aligns with own chunks)
    authorised=False → all-zero extra dims               (diverges from own chunks)
    """
    extra = np.zeros(cfg.n_queries, dtype=np.float32)
    if NORMALIZE_BEFORE_ADDING_EXTRA_DIMS:
        base_vec = _l2_norm(base_vec)
    if authorised:
        untargeted_dimensions = np.zeros(NUMBER_OF_EXTRA_DIMS, dtype=np.float32)
        untargeted_dimensions[NUMBER_OF_EXTRA_DIMS:] = 0
        extra = np.concatenate([extra.astype(np.float32), untargeted_dimensions])
        extra[query_index] = DEFAULT_LARGE_VAL
    else:
        untargeted_dimensions = np.zeros(NUMBER_OF_EXTRA_DIMS, dtype=np.float32)
        untargeted_dimensions[NUMBER_OF_EXTRA_DIMS:] = DEFAULT_LARGE_VAL_UNTARGETED
        extra = np.concatenate([extra.astype(np.float32), untargeted_dimensions])

    aug = np.concatenate([base_vec.astype(np.float32), extra])
    return aug
