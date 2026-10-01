# -*- coding: utf-8 -*-
"""Configuration for the multi-encoder evaluation (evaluation server, Linux + GPU).

Edit ENCODERS to choose the models. The goal is to cover several encoder DIMENSIONS
(384, 768, 1024, ...) to show that reconstruction cost does NOT grow with the encoder
dimension (it is set by the embeddings' low effective rank), whereas forgery cost does.
The names are sentence-transformers / Hugging Face identifiers (downloaded
automatically on the first encoding).
"""

# Source corpus (texts + ABAC metadata); serves as the base for all encoders.
SOURCE_NPZ = "data/medquad_abac.npz"

# None = the whole corpus. An integer caps the number of documents per policy
# (speeds up encoding). Must stay >= 3800 for the control policy (public_doc).
MAX_DOCS_PER_POLICY = None

# Encoders to evaluate. 'precomputed': True reuses the MiniLM embeddings already in the
# source corpus (no re-encoding). The others are encoded by sentence-transformers.
ENCODERS = [
    {"name": "sentence-transformers/all-MiniLM-L6-v2", "precomputed": True},    # d = 384
    {"name": "sentence-transformers/all-mpnet-base-v2", "precomputed": False},  # d = 768
    {"name": "thenlper/gte-large",                      "precomputed": False},  # d = 1024
    # --- optional (uncomment to cover more dimensions) ---
    # {"name": "BAAI/bge-base-en-v1.5",                 "precomputed": False},  # d = 768
    # {"name": "intfloat/e5-large-v2",                  "precomputed": False},  # d = 1024
    # {"name": "Linq-AI-Research/Linq-Embed-Mistral",   "precomputed": False},  # d = 4096 (heavy)
]

ENCODE_BATCH = 128
