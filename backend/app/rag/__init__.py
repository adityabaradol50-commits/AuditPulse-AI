"""AuditPulse AI Hybrid RAG Engine package.

Combines Qdrant dense vector search and BM25Okapi sparse keyword search
with Reciprocal Rank Fusion (RRF).
"""

from app.rag.indexer import (
    CodeChunk,
    build_bm25_index,
    chunk_code,
    generate_dense_embedding,
    get_qdrant_client,
    load_source_files,
    tokenize_code,
)
from app.rag.retriever import (
    HybridRetriever,
    RetrievedItem,
    reciprocal_rank_fusion,
)

__all__ = [
    "HybridRetriever",
    "RetrievedItem",
    "reciprocal_rank_fusion",
    "CodeChunk",
    "chunk_code",
    "tokenize_code",
    "load_source_files",
    "generate_dense_embedding",
    "get_qdrant_client",
    "build_bm25_index",
]
