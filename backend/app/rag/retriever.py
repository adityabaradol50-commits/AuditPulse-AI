"""Retriever module for AuditPulse AI Hybrid RAG Engine.

Combines Dense Vector Retrieval (Qdrant) and Sparse Keyword Retrieval (BM25Okapi)
using Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import asyncio
import inspect
import os
from dataclasses import dataclass, field
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Union,
)

from qdrant_client import AsyncQdrantClient, QdrantClient, models
from rank_bm25 import BM25Okapi

from app.rag.indexer import (
    CodeChunk,
    build_bm25_index,
    chunk_id_to_uuid,
    generate_dense_embedding,
    get_qdrant_client,
    tokenize_code,
)


@dataclass
class RetrievedItem:
    """A ranked context item returned by hybrid retrieval with rich metadata."""

    chunk_id: str
    content: str
    file_path: str
    start_line: int
    end_line: int
    score: float
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def code_snippet(self) -> str:
        """Alias for content representing the code snippet."""
        return self.content

    @property
    def line_numbers(self) -> Dict[str, int]:
        """Dictionary of line boundaries (start and end)."""
        return {"start": self.start_line, "end": self.end_line}

    def __getitem__(self, key: str) -> Any:
        """Support dict-style access (e.g. item['file_path'])."""
        if key == "code_snippet":
            return self.code_snippet
        if key == "line_numbers":
            return self.line_numbers
        if hasattr(self, key):
            return getattr(self, key)
        if key in self.metadata:
            return self.metadata[key]
        raise KeyError(key)

    def to_dict(self) -> Dict[str, Any]:
        """Convert item to a standard dictionary payload."""
        return {
            "chunk_id": self.chunk_id,
            "file_path": self.file_path,
            "code_snippet": self.code_snippet,
            "line_numbers": self.line_numbers,
            "score": self.score,
            "dense_rank": self.dense_rank,
            "sparse_rank": self.sparse_rank,
            "metadata": self.metadata,
        }


def _extract_id(item: Any) -> str:
    """Helper to extract a unique document ID from various object types."""
    if hasattr(item, "chunk_id"):
        return str(item.chunk_id)
    if isinstance(item, dict):
        return str(
            item.get("chunk_id")
            or item.get("id")
            or f"{item.get('file_path', '')}#L{item.get('start_line', '')}"
        )
    return str(item)


def _build_retrieved_item(
    base: Any,
    score: float,
    dense_rank: Optional[int] = None,
    sparse_rank: Optional[int] = None,
) -> RetrievedItem:
    """Build a RetrievedItem from a CodeChunk, RetrievedItem, or dict."""
    if isinstance(base, RetrievedItem):
        return RetrievedItem(
            chunk_id=base.chunk_id,
            content=base.content,
            file_path=base.file_path,
            start_line=base.start_line,
            end_line=base.end_line,
            score=score,
            dense_rank=dense_rank if dense_rank is not None else base.dense_rank,
            sparse_rank=sparse_rank if sparse_rank is not None else base.sparse_rank,
            metadata=dict(base.metadata),
        )
    if isinstance(base, CodeChunk):
        return RetrievedItem(
            chunk_id=base.chunk_id,
            content=base.content,
            file_path=base.file_path,
            start_line=base.start_line,
            end_line=base.end_line,
            score=score,
            dense_rank=dense_rank,
            sparse_rank=sparse_rank,
            metadata=dict(base.metadata),
        )
    if isinstance(base, dict):
        line_num = base.get("line_numbers", {})
        start_line = (
            base.get("start_line")
            if base.get("start_line") is not None
            else (line_num.get("start", 1) if isinstance(line_num, dict) else 1)
        )
        end_line = (
            base.get("end_line")
            if base.get("end_line") is not None
            else (line_num.get("end", 1) if isinstance(line_num, dict) else 1)
        )
        content = base.get("content") or base.get("code_snippet") or ""
        file_path = base.get("file_path", "unknown")
        chunk_id = base.get("chunk_id") or f"{file_path}#L{start_line}-L{end_line}"
        metadata = base.get("metadata", {})
        return RetrievedItem(
            chunk_id=chunk_id,
            content=content,
            file_path=file_path,
            start_line=int(start_line),
            end_line=int(end_line),
            score=score,
            dense_rank=dense_rank,
            sparse_rank=sparse_rank,
            metadata=dict(metadata),
        )

    # Fallback for plain string / object
    return RetrievedItem(
        chunk_id=str(base),
        content=str(base),
        file_path="unknown",
        start_line=1,
        end_line=1,
        score=score,
        dense_rank=dense_rank,
        sparse_rank=sparse_rank,
    )


def reciprocal_rank_fusion(
    dense_hits: Sequence[Any],
    sparse_hits: Sequence[Any],
    k: int = 60,
    top_n: int = 5,
) -> List[RetrievedItem]:
    """Fuse dense and sparse ranked results using Reciprocal Rank Fusion (RRF).

    Formula:
        RRF_score(d) = sum_{m in {dense, sparse}} (1.0 / (k + rank_m(d)))
        where rank is 1-indexed (1, 2, 3...).

    Documents appearing in both lists receive higher scores, and duplicates
    are consolidated into a single ranked context item.
    """
    rrf_scores: Dict[str, float] = {}
    doc_items: Dict[str, Any] = {}
    dense_ranks: Dict[str, int] = {}
    sparse_ranks: Dict[str, int] = {}

    # Process dense rankings
    for rank, item in enumerate(dense_hits, start=1):
        doc_id = _extract_id(item)
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k + rank))
        dense_ranks[doc_id] = rank
        if doc_id not in doc_items:
            doc_items[doc_id] = item

    # Process sparse rankings
    for rank, item in enumerate(sparse_hits, start=1):
        doc_id = _extract_id(item)
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k + rank))
        sparse_ranks[doc_id] = rank
        if doc_id not in doc_items:
            doc_items[doc_id] = item

    # Sort descending by RRF score
    sorted_doc_ids = sorted(
        rrf_scores.keys(), key=lambda did: rrf_scores[did], reverse=True
    )

    results: List[RetrievedItem] = []
    for doc_id in sorted_doc_ids[:top_n]:
        base_item = doc_items[doc_id]
        item = _build_retrieved_item(
            base=base_item,
            score=rrf_scores[doc_id],
            dense_rank=dense_ranks.get(doc_id),
            sparse_rank=sparse_ranks.get(doc_id),
        )
        results.append(item)

    return results


def _load_cross_encoder(model_name: str) -> Any:
    """Lazily load a sentence-transformers CrossEncoder if installed."""
    try:
        from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

        return CrossEncoder(model_name)
    except Exception:
        return None


class HybridRetriever:
    """Hybrid Retriever combining Qdrant dense vector search and BM25Okapi sparse search.

    Uses Reciprocal Rank Fusion (RRF) to merge and re-rank context candidates,
    with optional cross-encoder reranking when ``RERANKER_MODEL`` is configured.
    Supports in-memory Qdrant fallback for zero-dependency local execution.
    """

    def __init__(
        self,
        qdrant_client: Optional[Union[QdrantClient, AsyncQdrantClient]] = None,
        collection_name: str = "auditpulse_code_chunks",
        chunks: Optional[Sequence[CodeChunk]] = None,
        bm25_index: Optional[BM25Okapi] = None,
        embed_fn: Optional[
            Callable[[str], Union[List[float], Awaitable[List[float]]]]
        ] = None,
        embedding_dim: int = 64,
        rrf_k: int = 60,
        reranker_model: Optional[str] = None,
        rerank_fn: Optional[
            Callable[[str, List[str]], Union[Sequence[float], Awaitable[Sequence[float]]]]
        ] = None,
    ) -> None:
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.rrf_k = rrf_k
        self.embed_fn = embed_fn or (
            lambda text: generate_dense_embedding(text, dim=self.embedding_dim)
        )
        env_reranker = os.getenv("RERANKER_MODEL", "").strip()
        self.reranker_model: Optional[str] = (
            reranker_model if reranker_model is not None else (env_reranker or None)
        )
        self.rerank_fn = rerank_fn
        self._cross_encoder: Any = None
        self._reranker_loaded: bool = False

        # Initialize Qdrant Client (in-memory fallback if not supplied)
        self.client = qdrant_client or get_qdrant_client(in_memory=True)
        self.is_async_client = isinstance(self.client, AsyncQdrantClient)

        self.chunks: List[CodeChunk] = list(chunks) if chunks else []
        self.chunk_map: Dict[str, CodeChunk] = {c.chunk_id: c for c in self.chunks}
        self.bm25: Optional[BM25Okapi] = bm25_index
        self.tokenized_corpus: List[List[str]] = []

        if self.chunks and self.bm25 is None:
            self._init_bm25(self.chunks)

        self._collection_initialized = False

    def _init_bm25(self, chunks: Sequence[CodeChunk]) -> None:
        """Initialize BM25 index from chunks."""
        self.chunks = list(chunks)
        self.chunk_map = {c.chunk_id: c for c in self.chunks}
        self.bm25, self.tokenized_corpus = build_bm25_index(self.chunks)

    def _get_embedding(self, text: str) -> List[float]:
        """Compute dense vector embedding synchronously."""
        res = self.embed_fn(text)
        if inspect.isawaitable(res):
            # For async embedder in sync context, run via event loop
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        return pool.submit(asyncio.run, res).result()
                return loop.run_until_complete(res)
            except Exception:
                return asyncio.run(res)
        return res  # type: ignore

    async def _aget_embedding(self, text: str) -> List[float]:
        """Compute dense vector embedding asynchronously."""
        res = self.embed_fn(text)
        if inspect.isawaitable(res):
            return await res
        return res  # type: ignore

    def _ensure_collection_sync(self) -> None:
        """Ensure Qdrant collection exists (sync client)."""
        if self._collection_initialized or self.is_async_client:
            return
        client: QdrantClient = self.client  # type: ignore
        try:
            if not client.collection_exists(self.collection_name):
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.embedding_dim,
                        distance=models.Distance.COSINE,
                    ),
                )
            self._collection_initialized = True
        except Exception:
            self._collection_initialized = True

    async def _ensure_collection_async(self) -> None:
        """Ensure Qdrant collection exists (async client)."""
        if self._collection_initialized:
            return
        if not self.is_async_client:
            self._ensure_collection_sync()
            return

        client: AsyncQdrantClient = self.client  # type: ignore
        try:
            exists = await client.collection_exists(self.collection_name)
            if not exists:
                await client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.embedding_dim,
                        distance=models.Distance.COSINE,
                    ),
                )
            self._collection_initialized = True
        except Exception:
            self._collection_initialized = True

    def index(self, chunks: Sequence[CodeChunk]) -> None:
        """Index chunks synchronously into BM25 and Qdrant."""
        self._init_bm25(chunks)
        if not chunks:
            return

        if self.is_async_client:
            asyncio.run(self.aindex(chunks))
            return

        self._ensure_collection_sync()
        client: QdrantClient = self.client  # type: ignore

        points = []
        for chunk in chunks:
            vec = self._get_embedding(chunk.content)
            pt_id = chunk_id_to_uuid(chunk.chunk_id)
            payload = {
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "file_path": chunk.file_path,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "metadata": chunk.metadata,
            }
            points.append(models.PointStruct(id=pt_id, vector=vec, payload=payload))

        client.upsert(collection_name=self.collection_name, points=points)

    async def aindex(self, chunks: Sequence[CodeChunk]) -> None:
        """Index chunks asynchronously into BM25 and Qdrant."""
        self._init_bm25(chunks)
        if not chunks:
            return

        await self._ensure_collection_async()

        points = []
        for chunk in chunks:
            vec = await self._aget_embedding(chunk.content)
            pt_id = chunk_id_to_uuid(chunk.chunk_id)
            payload = {
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "file_path": chunk.file_path,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "metadata": chunk.metadata,
            }
            points.append(models.PointStruct(id=pt_id, vector=vec, payload=payload))

        if self.is_async_client:
            client: AsyncQdrantClient = self.client  # type: ignore
            await client.upsert(collection_name=self.collection_name, points=points)
        else:
            client_sync: QdrantClient = self.client  # type: ignore
            await asyncio.to_thread(
                client_sync.upsert,
                collection_name=self.collection_name,
                points=points,
            )

    async def search_dense(self, query: str, limit: int = 10) -> List[RetrievedItem]:
        """Perform dense vector retrieval against Qdrant."""
        if not self.chunks and not self._collection_initialized:
            return []

        query_vec = await self._aget_embedding(query)
        await self._ensure_collection_async()

        scored_points = []
        try:
            if self.is_async_client:
                aclient: AsyncQdrantClient = self.client  # type: ignore
                if hasattr(aclient, "query_points"):
                    res = await aclient.query_points(
                        collection_name=self.collection_name,
                        query=query_vec,
                        limit=limit,
                    )
                    scored_points = getattr(res, "points", res)
                else:
                    scored_points = await aclient.search(  # type: ignore
                        collection_name=self.collection_name,
                        query_vector=query_vec,
                        limit=limit,
                    )
            else:
                sclient: QdrantClient = self.client  # type: ignore
                if hasattr(sclient, "query_points"):
                    res = await asyncio.to_thread(
                        sclient.query_points,
                        collection_name=self.collection_name,
                        query=query_vec,
                        limit=limit,
                    )
                    scored_points = getattr(res, "points", res)
                else:
                    scored_points = await asyncio.to_thread(
                        sclient.search,  # type: ignore
                        collection_name=self.collection_name,
                        query_vector=query_vec,
                        limit=limit,
                    )
        except Exception:
            scored_points = []

        retrieved: List[RetrievedItem] = []
        for rank, pt in enumerate(scored_points, start=1):
            payload = getattr(pt, "payload", {}) or {}
            chunk_id = payload.get("chunk_id", str(getattr(pt, "id", "")))
            content = payload.get("content", "")
            file_path = payload.get("file_path", "unknown")
            start_line = int(payload.get("start_line", 1))
            end_line = int(payload.get("end_line", 1))
            metadata = payload.get("metadata", {})
            score = float(getattr(pt, "score", 0.0))

            retrieved.append(
                RetrievedItem(
                    chunk_id=chunk_id,
                    content=content,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    score=score,
                    dense_rank=rank,
                    metadata=metadata,
                )
            )

        return retrieved

    def search_sparse(self, query: str, limit: int = 10) -> List[RetrievedItem]:
        """Perform sparse keyword retrieval against indexed chunks using BM25Okapi."""
        if not self.chunks or self.bm25 is None:
            return []

        query_tokens = tokenize_code(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        # Fallback to token frequency overlap if small corpus yields zero IDF
        if all(s == 0.0 for s in scores):
            query_set = set(query_tokens)
            scores = [
                float(sum(1 for t in doc if t in query_set))
                for doc in self.tokenized_corpus
            ]

        # Rank candidates by score descending
        indexed_scores = [
            (idx, float(score))
            for idx, score in enumerate(scores)
            if score > 0.0
        ]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        retrieved: List[RetrievedItem] = []
        for rank, (idx, score) in enumerate(indexed_scores[:limit], start=1):
            chunk = self.chunks[idx]
            retrieved.append(
                RetrievedItem(
                    chunk_id=chunk.chunk_id,
                    content=chunk.content,
                    file_path=chunk.file_path,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    score=score,
                    sparse_rank=rank,
                    metadata=dict(chunk.metadata),
                )
            )

        return retrieved

    def reciprocal_rank_fusion(
        self,
        dense_hits: Sequence[Any],
        sparse_hits: Sequence[Any],
        k: Optional[int] = None,
        top_n: Optional[int] = None,
    ) -> List[RetrievedItem]:
        """Instance method for Reciprocal Rank Fusion."""
        fuse_k = k if k is not None else self.rrf_k
        fuse_top = top_n if top_n is not None else 5
        return reciprocal_rank_fusion(
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            k=fuse_k,
            top_n=fuse_top,
        )

    def _resolve_reranker(self) -> Any:
        """Lazily resolve a cross-encoder instance if configured and installed."""
        if not self.reranker_model:
            return None
        if not self._reranker_loaded:
            self._cross_encoder = _load_cross_encoder(self.reranker_model)
            self._reranker_loaded = True
        return self._cross_encoder

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedItem],
        top_n: int = 5,
    ) -> List[RetrievedItem]:
        """Rerank fused RRF candidates with a cross-encoder if configured.

        Falls back to existing RRF order if no reranker is configured,
        ``sentence_transformers`` is unavailable, or scoring raises an error.
        """
        items = list(candidates)
        if not items:
            return []

        passages = [item.content for item in items]
        scores: Optional[Sequence[float]] = None

        if self.rerank_fn is not None:
            try:
                raw_scores = self.rerank_fn(query, passages)
                if inspect.isawaitable(raw_scores):
                    scores = await raw_scores
                else:
                    scores = raw_scores
            except Exception:
                scores = None
        elif self.reranker_model:
            model = self._resolve_reranker()
            if model is not None:
                try:
                    pairs = [(query, text) for text in passages]
                    raw_scores = await asyncio.to_thread(model.predict, pairs)
                    scores = [float(s) for s in raw_scores]
                except Exception:
                    scores = None

        if scores is None or len(scores) != len(items):
            return items[:top_n]

        rescored: List[RetrievedItem] = []
        for item, rerank_score in zip(items, scores):
            meta = dict(item.metadata)
            meta["rrf_score"] = item.score
            rescored.append(
                RetrievedItem(
                    chunk_id=item.chunk_id,
                    content=item.content,
                    file_path=item.file_path,
                    start_line=item.start_line,
                    end_line=item.end_line,
                    score=float(rerank_score),
                    dense_rank=item.dense_rank,
                    sparse_rank=item.sparse_rank,
                    metadata=meta,
                )
            )

        rescored.sort(key=lambda it: it.score, reverse=True)
        return rescored[:top_n]

    async def retrieve(self, query: str, top_n: int = 5) -> List[RetrievedItem]:
        """Perform full hybrid retrieval using dense search, sparse BM25 search, RRF, and optional reranking.

        Returns top_n context items with complete metadata (file path, code snippet, line numbers).
        """
        if not query or not query.strip():
            return []

        rerank_enabled = self.rerank_fn is not None or bool(self.reranker_model)
        candidate_pool = max(top_n, 12) if rerank_enabled else top_n
        fetch_limit = max(candidate_pool * 2, 15) if rerank_enabled else max(top_n * 2, 10)

        # Run dense and sparse search
        dense_hits, sparse_hits = await asyncio.gather(
            self.search_dense(query, limit=fetch_limit),
            asyncio.to_thread(self.search_sparse, query, limit=fetch_limit),
        )

        # Merge with Reciprocal Rank Fusion
        fused = self.reciprocal_rank_fusion(
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            k=self.rrf_k,
            top_n=candidate_pool,
        )

        if rerank_enabled:
            return await self.rerank(query=query, candidates=fused, top_n=top_n)

        return fused[:top_n]

    def retrieve_sync(self, query: str, top_n: int = 5) -> List[RetrievedItem]:
        """Synchronous wrapper for retrieve."""
        return asyncio.run(self.retrieve(query=query, top_n=top_n))

