# -*- coding: utf-8 -*-
"""geoac (minimal bundle version): io + embeddings only.

The full lab package also imports keys/transforms/pairs/evaluate/...; here we keep only
what is strictly needed for the related-work evaluation, to stay a lightweight bundle.
"""
from . import io, embeddings

__all__ = ["io", "embeddings"]
