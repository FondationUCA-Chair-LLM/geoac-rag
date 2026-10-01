# -*- coding: utf-8 -*-
"""Known-plaintext attacks (KPA) against the stored vectors, with a shared interface.

Two attacks that compromise two different properties, named after their EFFECT (the shared method,
'linear inversion' via pseudo-inverse, lives in `_common.fit_linear_map`):

  embedding_recovery  : v' -> e  -- compromises CONFIDENTIALITY (recover the plaintext embedding)
  policy_impersonation: e -> v'  -- compromises ACCESS CONTROL (impersonate an authorized user)

Each attack exposes `run(...) -> {...}`. The runners in `scripts/` compose a construction
(see `geoac.transforms` / `pipelines`) with an attack and write a CSV.
"""
from . import embedding_recovery
from . import policy_impersonation
from ._common import topk_indices, recovery_at_k, nstar_from_curve, default_grid, fit_linear_map

__all__ = ["embedding_recovery", "policy_impersonation",
           "topk_indices", "recovery_at_k", "nstar_from_curve", "default_grid", "fit_linear_map"]
