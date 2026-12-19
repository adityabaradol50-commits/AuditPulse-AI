"""Indexer module for AuditPulse AI Hybrid RAG Engine.

Handles source code loading, intelligent code chunking, code-aware tokenization,
deterministic dense vector embeddings, and in-memory/local Qdrant initialization.
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from qdrant_client import AsyncQdrantClient, QdrantClient, models
from rank_bm25 import BM25Okapi


@dataclass
class CodeChunk:
    """Represents a chunk of source code with precise file and line metadata."""

    chunk_id: str
    content: str
    file_path: str
    start_line: int
    end_line: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "metadata": self.metadata,
        }


def tokenize_code(text: str) -> List[str]:
    """Tokenize source code for BM25 lexical keyword search.

    Preserves code identifiers and breaks camelCase, PascalCase, and snake_case
    into sub-tokens so that semantic keywords are discoverable.
    """
    if not text:
        return []

    tokens: List[str] = []
    # Match alphanumeric words, identifiers, and digits
    raw_words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", text)

    for word in raw_words:
        lowered = word.lower()
        tokens.append(lowered)

        # Break snake_case
        if "_" in word:
            parts = [p.lower() for p in word.split("_") if p]
            tokens.extend(parts)

        # Break camelCase and PascalCase
        camel_parts = re.findall(
            r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)|\d+", word
        )
        if len(camel_parts) > 1:
            for part in camel_parts:
                tokens.append(part.lower())

    return tokens


def _chunk_by_lines(
    content: str,
    file_path: str,
    chunk_size: int = 30,
    overlap: int = 5,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> List[CodeChunk]:
    """Fallback overlapping line-based code chunker."""
    lines = content.splitlines()
    total_lines = len(lines)
    chunks: List[CodeChunk] = []

    if total_lines <= chunk_size:
        chunk_id = f"{file_path}#L1-L{total_lines}"
        chunks.append(
            CodeChunk(
                chunk_id=chunk_id,
                content=content,
                file_path=file_path,
                start_line=1,
                end_line=total_lines,
                metadata=dict(extra_metadata or {}),
            )
        )
        return chunks

    step = max(1, chunk_size - overlap)
    start_idx = 0

    while start_idx < total_lines:
        end_idx = min(start_idx + chunk_size, total_lines)
        chunk_lines = lines[start_idx:end_idx]
        chunk_content = "\n".join(chunk_lines)

        start_line = start_idx + 1
        end_line = end_idx
        chunk_id = f"{file_path}#L{start_line}-L{end_line}"

        chunks.append(
            CodeChunk(
                chunk_id=chunk_id,
                content=chunk_content,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                metadata=dict(extra_metadata or {}),
            )
        )

        if end_idx >= total_lines:
            break
        start_idx += step

    return chunks


def _chunk_python_ast(
    content: str,
    file_path: str,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Optional[List[CodeChunk]]:
    """Split Python source code cleanly at top-level function/class AST boundaries.

    Returns ``None`` on syntax errors or when no function/class definitions
    are present so the caller can fall back to line-based chunking.
    """
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return None

    ast_defs = [
        node
        for node in ast.iter_child_nodes(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if not ast_defs:
        return None

    lines = content.splitlines()
    total_lines = len(lines)
    chunks: List[CodeChunk] = []
    base_meta = dict(extra_metadata or {})
    cursor = 1  # 1-indexed next line not yet emitted

    def _emit_module_span(span_start: int, span_end: int) -> None:
        if span_start > span_end:
            return
        span_lines = lines[span_start - 1 : span_end]
        span_text = "\n".join(span_lines)
        if not span_text.strip():
            return
        meta = {**base_meta, "chunking": "ast", "ast_type": "module_block"}
        chunks.append(
            CodeChunk(
                chunk_id=f"{file_path}#L{span_start}-L{span_end}",
                content=span_text,
                file_path=file_path,
                start_line=span_start,
                end_line=span_end,
                metadata=meta,
            )
        )

    for node in sorted(ast_defs, key=lambda n: n.lineno):
        dec_lines = [d.lineno for d in getattr(node, "decorator_list", [])]
        start_line = min(dec_lines + [node.lineno])
        end_line = int(getattr(node, "end_lineno", None) or node.lineno)

        if start_line > cursor:
            _emit_module_span(cursor, start_line - 1)

        block_lines = lines[start_line - 1 : end_line]
        block_text = "\n".join(block_lines)
        if block_text.strip():
            kind = (
                "class"
                if isinstance(node, ast.ClassDef)
                else "async_function"
                if isinstance(node, ast.AsyncFunctionDef)
                else "function"
            )
            meta = {
                **base_meta,
                "chunking": "ast",
                "ast_type": kind,
                "symbol_name": node.name,
            }
            chunks.append(
                CodeChunk(
                    chunk_id=f"{file_path}#L{start_line}-L{end_line}",
                    content=block_text,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    metadata=meta,
                )
            )
        cursor = max(cursor, end_line + 1)

    if cursor <= total_lines:
        _emit_module_span(cursor, total_lines)

    return chunks if chunks else None


def chunk_code(
    content: str,
    file_path: str = "snippet.code",
    chunk_size: int = 30,
    overlap: int = 5,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> List[CodeChunk]:
    """Split source code into chunks using AST boundaries for Python files.

    Falls back to overlapping line-based chunking for non-Python files
    (e.g. Solidity, TS/JS, Markdown), Python scripts without function/class
    definitions, or files with syntax errors.
    """
    if not content or not content.strip():
        return []

    if file_path.lower().endswith(".py"):
        ast_chunks = _chunk_python_ast(
            content=content,
            file_path=file_path,
            extra_metadata=extra_metadata,
        )
        if ast_chunks is not None:
            return ast_chunks

    return _chunk_by_lines(
        content=content,
        file_path=file_path,
        chunk_size=chunk_size,
        overlap=overlap,
        extra_metadata=extra_metadata,
    )


def load_source_files(
    directory: Union[str, Path],
    extensions: Sequence[str] = (
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".sol",
        ".md",
        ".json",
        ".yaml",
        ".yml",
    ),
    ignore_patterns: Sequence[str] = (
        ".venv",
        "node_modules",
        ".git",
        ".next",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
    ),
) -> List[Dict[str, Any]]:
    """Scan a directory and load eligible source code files."""
    root_path = Path(directory)
    loaded_files: List[Dict[str, Any]] = []

    if not root_path.exists():
        return loaded_files

    for path in root_path.rglob("*"):
        if not path.is_file():
            continue

        rel_path_str = str(path.relative_to(root_path)).replace("\\", "/")

        # Skip ignored directories
        if any(ign in rel_path_str for ign in ignore_patterns):
            continue

        if path.suffix.lower() in extensions:
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
                loaded_files.append(
                    {
                        "file_path": rel_path_str,
                        "content": content,
                        "extension": path.suffix.lower(),
                        "lines_count": len(content.splitlines()),
                    }
                )
            except Exception:
                continue

    return loaded_files


def _l2_normalize(vec: List[float]) -> List[float]:
    """L2-normalize a dense vector, returning a unit vector."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0.0:
        return [float(x / norm) for x in vec]
    if vec:
        normalized = [0.0] * len(vec)
        normalized[0] = 1.0
        return normalized
    return vec


def _fit_dimension(vec: List[float], dim: int) -> List[float]:
    """Resize vector to match the configured Qdrant collection dimension."""
    if len(vec) == dim:
        return _l2_normalize(vec)
    if len(vec) > dim:
        return _l2_normalize(vec[:dim])
    return _l2_normalize(vec + [0.0] * (dim - len(vec)))


def _generate_deterministic_embedding(text: str, dim: int = 64) -> List[float]:
    """Deterministic unit-normalized hashing projection for offline/mock execution."""
    if not text:
        return [0.0] * dim

    vec = [0.0] * dim
    words = tokenize_code(text)
    if not words:
        words = text.lower().split()
    if not words:
        words = [text]

    for word in words:
        digest = hashlib.sha256(word.encode("utf-8")).digest()
        # Derive primary bucket index and sign from hash bytes
        idx = int.from_bytes(digest[:2], byteorder="little") % dim
        sign = 1.0 if (digest[2] % 2 == 0) else -1.0
        vec[idx] += sign

        # Secondary distribution bucket for higher entropy
        idx2 = int.from_bytes(digest[3:5], byteorder="little") % dim
        sign2 = 1.0 if (digest[5] % 2 == 0) else -1.0
        vec[idx2] += sign2 * 0.5

    return _l2_normalize(vec)


def _generate_openai_embedding(text: str, dim: int, api_key: str) -> List[float]:
    """Generate a dense embedding via OpenAI Embeddings API."""
    from openai import OpenAI

    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    client = OpenAI(api_key=api_key, timeout=10.0)
    response = client.embeddings.create(
        input=text,
        model=model,
        dimensions=dim,
    )
    embedding = list(response.data[0].embedding)
    return _fit_dimension(embedding, dim)


def _generate_local_embedding(
    text: str, dim: int, model_name: str
) -> Optional[List[float]]:
    """Optionally compute local embeddings via FastEmbed or SentenceTransformers."""
    try:
        from fastembed import TextEmbedding  # type: ignore[import-not-found]

        embedder = TextEmbedding(model_name=model_name)
        vec = list(next(embedder.embed([text])))
        return _fit_dimension([float(x) for x in vec], dim)
    except Exception:
        pass

    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        model = SentenceTransformer(model_name)
        vec = model.encode(text, normalize_embeddings=True).tolist()
        return _fit_dimension([float(x) for x in vec], dim)
    except Exception:
        return None


def generate_dense_embedding(
    text: str, dim: int = 64, use_api: Optional[bool] = None
) -> List[float]:
    """Generate a unit-normalized dense embedding for text.

    Uses OpenAI Embeddings when ``OPENAI_API_KEY`` is configured (or an optional
    local model via ``LOCAL_EMBEDDING_MODEL``), and falls back gracefully to the
    deterministic hashing projection when offline or when no API key is set.
    """
    if not text:
        return [0.0] * dim

    if use_api is not False:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if api_key:
            try:
                return _generate_openai_embedding(text, dim=dim, api_key=api_key)
            except Exception:
                # Graceful fallback on transient network, auth, or quota errors
                pass

        local_model = os.getenv("LOCAL_EMBEDDING_MODEL", "").strip()
        if local_model:
            local_vec = _generate_local_embedding(text, dim=dim, model_name=local_model)
            if local_vec is not None:
                return local_vec

    return _generate_deterministic_embedding(text, dim=dim)


def get_qdrant_client(
    url: Optional[str] = None,
    api_key: Optional[str] = None,
    in_memory: bool = False,
    prefer_async: bool = False,
) -> Union[QdrantClient, AsyncQdrantClient]:
    """Initialize a Qdrant client with automatic in-memory fallback.

    If url is not provided or connection fails, falls back gracefully to an
    in-memory client (':memory:') suitable for testing and local dev.
    """
    client_cls = AsyncQdrantClient if prefer_async else QdrantClient

    if in_memory or not url or url == ":memory:":
        return client_cls(":memory:")

    target_url = url or os.getenv("QDRANT_URL", ":memory:")
    target_key = api_key or os.getenv("QDRANT_API_KEY")

    if target_url == ":memory:":
        return client_cls(":memory:")

    try:
        return client_cls(url=target_url, api_key=target_key, timeout=3.0)
    except Exception:
        # Graceful fallback to memory on network/connection failure
        return client_cls(":memory:")


def build_bm25_index(chunks: Sequence[CodeChunk]) -> Tuple[BM25Okapi, List[List[str]]]:
    """Build a BM25Okapi index from a sequence of CodeChunks."""
    tokenized_corpus = [tokenize_code(chunk.content) for chunk in chunks]
    if not tokenized_corpus:
        # Dummy corpus to prevent zero-division in rank_bm25
        tokenized_corpus = [["empty"]]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, tokenized_corpus


def chunk_id_to_uuid(chunk_id: str) -> str:
    """Convert an arbitrary chunk ID string to a deterministic UUID for Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

