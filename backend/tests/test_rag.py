"""Tests for AuditPulse AI Hybrid RAG Engine.

Validates:
1. BM25 keyword matching and code tokenization.
2. Reciprocal Rank Fusion (RRF) math, deduplication, and ordering.
3. End-to-end HybridRetriever integration with Qdrant and BM25.
"""

import pytest
from app.rag.indexer import (
    CodeChunk,
    chunk_code,
    generate_dense_embedding,
    get_qdrant_client,
    tokenize_code,
)
from app.rag.retriever import (
    HybridRetriever,
    RetrievedItem,
    reciprocal_rank_fusion,
)


# ============================================================================
# 1. Tokenizer and Chunking Tests
# ============================================================================


def test_tokenize_code_basic_and_splits():
    """Test that tokenize_code properly tokenizes identifiers and breaks conventions."""
    code = "function withdrawAmount(address payable msgSender) external;"
    tokens = tokenize_code(code)

    # Base lowered tokens
    assert "function" in tokens
    assert "external" in tokens

    # camelCase / PascalCase splits
    assert "withdrawamount" in tokens
    assert "withdraw" in tokens
    assert "amount" in tokens
    assert "msgsender" in tokens
    assert "msg" in tokens
    assert "sender" in tokens


def test_tokenize_code_snake_case():
    """Test snake_case tokenization in Python/FastAPI code."""
    code = "def check_audit_health_status(db_conn_pool):"
    tokens = tokenize_code(code)

    assert "check_audit_health_status" in tokens
    assert "check" in tokens
    assert "audit" in tokens
    assert "health" in tokens
    assert "status" in tokens
    assert "db" in tokens
    assert "conn" in tokens
    assert "pool" in tokens


def test_chunk_code_small_and_large():
    """Test line-based code chunking with start and end line tracking."""
    small_code = "line1\nline2\nline3\nline4\nline5"
    chunks = chunk_code(small_code, file_path="test.py", chunk_size=10)
    assert len(chunks) == 1
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 5
    assert chunks[0].file_path == "test.py"
    assert "test.py#L1-L5" == chunks[0].chunk_id

    # Larger code requiring multi-chunk overlap
    large_code = "\n".join([f"line_{i}" for i in range(1, 41)])
    multi_chunks = chunk_code(
        large_code, file_path="contract.sol", chunk_size=20, overlap=5
    )
    assert len(multi_chunks) > 1
    assert multi_chunks[0].start_line == 1
    assert multi_chunks[0].end_line == 20
    assert multi_chunks[1].start_line == 16  # 20 - 5 + 1


def test_dense_embedding_deterministic():
    """Test that dense embeddings are reproducible and unit normalized."""
    text1 = "contract VaultDeposit { mapping(address => uint) balances; }"
    text2 = "contract VaultDeposit { mapping(address => uint) balances; }"
    text3 = "import React from 'react';"

    emb1 = generate_dense_embedding(text1, dim=32)
    emb2 = generate_dense_embedding(text2, dim=32)
    emb3 = generate_dense_embedding(text3, dim=32)

    assert emb1 == emb2
    assert emb1 != emb3
    assert len(emb1) == 32

    # Verify unit norm
    norm1 = sum(x * x for x in emb1)
    assert pytest.approx(norm1, rel=1e-4) == 1.0


# ============================================================================
# 2. BM25 Keyword Matching Tests
# ============================================================================


def test_bm25_keyword_matching_on_code_samples():
    """Test that BM25 accurately ranks code samples containing search keywords."""
    chunks = [
        CodeChunk(
            chunk_id="chunk_reentrancy",
            content="function withdraw(uint amount) external { (bool s, ) = msg.sender.call{value: amount}(''); balances[msg.sender] -= amount; }",
            file_path="contracts/Vault.sol",
            start_line=20,
            end_line=25,
        ),
        CodeChunk(
            chunk_id="chunk_health",
            content="@app.get('/health')\ndef health_check():\n    return {'status': 'healthy', 'service': 'AuditPulse AI Backend'}",
            file_path="backend/app/main.py",
            start_line=12,
            end_line=17,
        ),
        CodeChunk(
            chunk_id="chunk_editor",
            content="const Editor = dynamic(() => import('@monaco-editor/react'), { ssr: false }); theme='vs-dark'",
            file_path="frontend/app/page.tsx",
            start_line=15,
            end_line=20,
        ),
        CodeChunk(
            chunk_id="chunk_database",
            content="CREATE TABLE users (id SERIAL PRIMARY KEY, username VARCHAR(50) UNIQUE NOT NULL, created_at TIMESTAMP);",
            file_path="db/schema.sql",
            start_line=1,
            end_line=3,
        ),
    ]

    retriever = HybridRetriever(chunks=chunks)

    # Test withdraw keyword query matches reentrancy chunk
    withdraw_hits = retriever.search_sparse("withdraw msg.sender", limit=2)
    assert len(withdraw_hits) >= 1
    assert withdraw_hits[0].chunk_id == "chunk_reentrancy"
    assert withdraw_hits[0].file_path == "contracts/Vault.sol"

    # Test health check query matches backend chunk
    health_hits = retriever.search_sparse("health check status", limit=2)
    assert len(health_hits) >= 1
    assert health_hits[0].chunk_id == "chunk_health"
    assert health_hits[0].file_path == "backend/app/main.py"

    # Test monaco editor query matches frontend chunk
    monaco_hits = retriever.search_sparse("monaco editor vs-dark", limit=2)
    assert len(monaco_hits) >= 1
    assert monaco_hits[0].chunk_id == "chunk_editor"


# ============================================================================
# 3. Reciprocal Rank Fusion (RRF) Logic & Deduplication Tests
# ============================================================================


def test_reciprocal_rank_fusion_scoring_and_deduplication():
    """Verify RRF mathematical formula, deduplication, and ranking behavior.

    Formula: RRF_score = sum(1.0 / (k + rank))
    With k=60:
      Rank 1: 1 / 61 ≈ 0.016393
      Rank 2: 1 / 62 ≈ 0.016129
      Rank 3: 1 / 63 ≈ 0.015873
    """
    dense_hits = [
        {"chunk_id": "doc_A", "content": "Content A", "file_path": "a.py", "start_line": 1, "end_line": 10},
        {"chunk_id": "doc_B", "content": "Content B", "file_path": "b.py", "start_line": 1, "end_line": 10},
        {"chunk_id": "doc_C", "content": "Content C", "file_path": "c.py", "start_line": 1, "end_line": 10},
    ]

    # In sparse hits, doc_A appears at rank 2, doc_D at rank 1, doc_B at rank 3
    sparse_hits = [
        {"chunk_id": "doc_D", "content": "Content D", "file_path": "d.py", "start_line": 1, "end_line": 10},
        {"chunk_id": "doc_A", "content": "Content A", "file_path": "a.py", "start_line": 1, "end_line": 10},
        {"chunk_id": "doc_B", "content": "Content B", "file_path": "b.py", "start_line": 1, "end_line": 10},
    ]

    # Run RRF with k=60
    fused = reciprocal_rank_fusion(dense_hits, sparse_hits, k=60, top_n=10)

    # 1. Check deduplication: only 4 unique documents (A, B, C, D)
    fused_ids = [item.chunk_id for item in fused]
    assert len(fused_ids) == 4
    assert len(fused_ids) == len(set(fused_ids))

    # 2. Check exact math:
    # doc_A: rank 1 in dense (1/61) + rank 2 in sparse (1/62)
    expected_score_a = (1.0 / 61.0) + (1.0 / 62.0)
    # doc_B: rank 2 in dense (1/62) + rank 3 in sparse (1/63)
    expected_score_b = (1.0 / 62.0) + (1.0 / 63.0)
    # doc_D: rank 1 in sparse (1/61)
    expected_score_d = 1.0 / 61.0
    # doc_C: rank 3 in dense (1/63)
    expected_score_c = 1.0 / 63.0

    score_map = {item.chunk_id: item.score for item in fused}
    assert pytest.approx(score_map["doc_A"], rel=1e-5) == expected_score_a
    assert pytest.approx(score_map["doc_B"], rel=1e-5) == expected_score_b
    assert pytest.approx(score_map["doc_D"], rel=1e-5) == expected_score_d
    assert pytest.approx(score_map["doc_C"], rel=1e-5) == expected_score_c

    # 3. Check ordering: doc_A > doc_B > doc_D > doc_C
    assert fused[0].chunk_id == "doc_A"
    assert fused[1].chunk_id == "doc_B"
    assert fused[2].chunk_id == "doc_D"
    assert fused[3].chunk_id == "doc_C"

    # 4. Strictly descending scores
    for i in range(len(fused) - 1):
        assert fused[i].score >= fused[i + 1].score


def test_rrf_top_n_and_custom_k():
    """Test that RRF respects top_n limit and custom k parameter."""
    dense_hits = [{"chunk_id": f"d_{i}", "content": f"code {i}"} for i in range(10)]
    sparse_hits = [{"chunk_id": f"s_{i}", "content": f"code {i}"} for i in range(10)]

    # top_n = 3
    top3 = reciprocal_rank_fusion(dense_hits, sparse_hits, k=20, top_n=3)
    assert len(top3) == 3

    # With k=10, rank 1 score should be 1 / (10 + 1) = 1/11
    top1 = reciprocal_rank_fusion(dense_hits[:1], [], k=10, top_n=1)
    assert pytest.approx(top1[0].score, rel=1e-5) == 1.0 / 11.0


# ============================================================================
# 4. End-to-End HybridRetriever Integration Tests
# ============================================================================


@pytest.mark.anyio
async def test_hybrid_retriever_end_to_end():
    """Test full hybrid retrieval workflow combining Qdrant and BM25."""
    sample_chunks = [
        CodeChunk(
            chunk_id="chunk_sec_01",
            content="""// Potential Reentrancy Risk
function withdraw(uint256 amount) external {
    require(balances[msg.sender] >= amount, 'Insufficient balance');
    (bool success, ) = msg.sender.call{value: amount}('');
    require(success, 'Transfer failed');
    balances[msg.sender] -= amount;
}""",
            file_path="contracts/VaultDeposit.sol",
            start_line=22,
            end_line=30,
            metadata={"severity": "critical", "category": "security"},
        ),
        CodeChunk(
            chunk_id="chunk_api_01",
            content="""@app.get('/health')
def health_check():
    return {
        'status': 'healthy',
        'service': 'AuditPulse AI Backend',
        'version': '0.1.0'
    }""",
            file_path="backend/app/main.py",
            start_line=15,
            end_line=23,
            metadata={"category": "api"},
        ),
        CodeChunk(
            chunk_id="chunk_ui_01",
            content="""export default function Home() {
    const [code, setCode] = useState(INITIAL_CODE);
    const [isAuditing, setIsAuditing] = useState(false);
    return <Editor height='100%' theme='vs-dark' />;
}""",
            file_path="frontend/app/page.tsx",
            start_line=45,
            end_line=55,
            metadata={"category": "frontend"},
        ),
    ]

    # Initialize in-memory retriever
    client = get_qdrant_client(in_memory=True)
    retriever = HybridRetriever(
        qdrant_client=client,
        collection_name="test_auditpulse_rag",
        embedding_dim=32,
        rrf_k=60,
    )

    # Index chunks
    await retriever.aindex(sample_chunks)

    # Query for reentrancy vulnerability
    results = await retriever.retrieve("withdraw msg.sender reentrancy", top_n=2)

    assert len(results) >= 1
    top_hit = results[0]

    # Verify top hit identity
    assert top_hit.chunk_id == "chunk_sec_01"
    assert top_hit.file_path == "contracts/VaultDeposit.sol"
    assert "withdraw" in top_hit.code_snippet
    assert top_hit.start_line == 22
    assert top_hit.end_line == 30
    assert top_hit.score > 0.0

    # Verify metadata and access styles
    assert top_hit.line_numbers == {"start": 22, "end": 30}
    assert top_hit["file_path"] == "contracts/VaultDeposit.sol"
    assert top_hit["code_snippet"] == top_hit.content
    assert top_hit["line_numbers"] == {"start": 22, "end": 30}
    assert top_hit["metadata"]["severity"] == "critical"

    # Verify to_dict() serialization
    as_dict = top_hit.to_dict()
    assert as_dict["file_path"] == "contracts/VaultDeposit.sol"
    assert "code_snippet" in as_dict
    assert as_dict["line_numbers"]["start"] == 22
    assert as_dict["line_numbers"]["end"] == 30
    assert as_dict["score"] > 0


def test_hybrid_retriever_sync_and_edge_cases():
    """Test sync wrapper and edge cases such as empty queries."""
    client = get_qdrant_client(in_memory=True)
    retriever = HybridRetriever(
        qdrant_client=client,
        collection_name="test_sync_rag",
        embedding_dim=32,
    )

    chunk = CodeChunk(
        chunk_id="chunk_1",
        content="def hello_world(): return 'hello'",
        file_path="app.py",
        start_line=1,
        end_line=2,
    )
    retriever.index([chunk])

    # Synchronous retrieval
    results = retriever.retrieve_sync("hello world", top_n=1)
    assert len(results) == 1
    assert results[0].chunk_id == "chunk_1"

    # Empty query should return empty list
    empty_res = retriever.retrieve_sync("", top_n=5)
    assert empty_res == []

    # Whitespace query
    ws_res = retriever.retrieve_sync("   ", top_n=5)
    assert ws_res == []


def test_dense_embedding_openai_and_fallback(monkeypatch):
    """Test real OpenAI embedding integration path and graceful offline fallback."""
    from app.rag import indexer

    # 1. With OPENAI_API_KEY set, calls _generate_openai_embedding
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key")
    called = {"count": 0}

    def fake_openai_embed(text: str, dim: int, api_key: str):
        called["count"] += 1
        assert api_key == "sk-test-fake-key"
        return [1.0] + [0.0] * (dim - 1)

    monkeypatch.setattr(indexer, "_generate_openai_embedding", fake_openai_embed)
    emb = generate_dense_embedding("reentrancy check", dim=16)
    assert called["count"] == 1
    assert len(emb) == 16
    assert emb[0] == 1.0

    # 2. If OpenAI raises, falls back cleanly to deterministic embedding
    def failing_openai_embed(text: str, dim: int, api_key: str):
        raise RuntimeError("API unreachable")

    monkeypatch.setattr(indexer, "_generate_openai_embedding", failing_openai_embed)
    fallback_emb = generate_dense_embedding("reentrancy check", dim=16)
    assert len(fallback_emb) == 16
    assert fallback_emb == generate_dense_embedding("reentrancy check", dim=16, use_api=False)


def test_chunk_code_python_ast_boundaries():
    """Verify AST-aware chunking splits Python code cleanly at function and class boundaries."""
    py_source = (
        "import os\n"
        "\n"
        "def helper_one(x: int) -> int:\n"
        "    \"\"\"Return x doubled.\"\"\"\n"
        "    return x * 2\n"
        "\n"
        "async def async_handler(req):\n"
        "    \"\"\"Handle async request.\"\"\"\n"
        "    return req\n"
        "\n"
        "class Auditor:\n"
        "    \"\"\"Audit runner.\"\"\"\n"
        "    def run(self):\n"
        "        return True\n"
    )
    chunks = chunk_code(py_source, file_path="service.py")
    # Expect module preamble + 3 top-level symbols
    symbols = [c.metadata.get("symbol_name") for c in chunks if c.metadata.get("symbol_name")]
    assert symbols == ["helper_one", "async_handler", "Auditor"]

    fn_chunk = next(c for c in chunks if c.metadata.get("symbol_name") == "helper_one")
    assert fn_chunk.start_line == 3
    assert fn_chunk.end_line == 5
    assert "Return x doubled." in fn_chunk.content
    assert fn_chunk.metadata["ast_type"] == "function"

    cls_chunk = next(c for c in chunks if c.metadata.get("symbol_name") == "Auditor")
    assert cls_chunk.start_line == 11
    assert cls_chunk.end_line == 14
    assert cls_chunk.metadata["ast_type"] == "class"


def test_chunk_code_ast_syntax_error_fallback():
    """Verify invalid Python syntax falls back cleanly to overlapping line chunking."""
    broken_py = "def broken(:\n" + "\n".join([f"x = {i}" for i in range(1, 35)])
    chunks = chunk_code(broken_py, file_path="broken.py", chunk_size=15, overlap=3)
    assert len(chunks) > 1
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 15


@pytest.mark.anyio
async def test_hybrid_retriever_reranker_reorders_candidates():
    """Verify cross-encoder reranking scores fused RRF candidates and returns top k."""
    chunks = [
        CodeChunk(
            chunk_id=f"doc_{i}",
            content=f"def handler_{i}(): # security audit check token_{i}\n    pass",
            file_path=f"src/mod_{i}.py",
            start_line=1,
            end_line=2,
        )
        for i in range(12)
    ]

    seen_counts = []

    def mock_rerank_fn(query: str, passages: list[str]) -> list[float]:
        seen_counts.append(len(passages))
        # Give doc_9 the highest semantic relevance score
        return [10.0 if "handler_9" in p else 0.1 for p in passages]

    retriever = HybridRetriever(
        qdrant_client=get_qdrant_client(in_memory=True),
        collection_name="test_rerank_path",
        embedding_dim=32,
        rerank_fn=mock_rerank_fn,
    )
    await retriever.aindex(chunks)

    results = await retriever.retrieve("security audit check", top_n=3)
    assert len(results) == 3
    assert seen_counts and seen_counts[0] >= 10
    assert results[0].chunk_id == "doc_9"
    assert results[0].score == pytest.approx(10.0)
    assert "rrf_score" in results[0].metadata


@pytest.mark.anyio
async def test_hybrid_retriever_reranker_model_fallback_when_unavailable(monkeypatch):
    """Verify RERANKER_MODEL falls back cleanly to RRF ordering when sentence_transformers is missing."""
    from app.rag import retriever as retriever_mod

    monkeypatch.setenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    monkeypatch.setattr(retriever_mod, "_load_cross_encoder", lambda name: None)

    chunks = [
        CodeChunk(
            chunk_id="sec_doc",
            content="function withdraw(uint amount) { msg.sender.call{value: amount}(''); }",
            file_path="Vault.sol",
            start_line=1,
            end_line=2,
        ),
        CodeChunk(
            chunk_id="ui_doc",
            content="export function Button() { return <button />; }",
            file_path="Button.tsx",
            start_line=1,
            end_line=2,
        ),
    ]

    retriever = HybridRetriever(
        qdrant_client=get_qdrant_client(in_memory=True),
        collection_name="test_rerank_fallback",
        embedding_dim=32,
    )
    await retriever.aindex(chunks)

    results = await retriever.retrieve("withdraw msg.sender", top_n=2)
    assert len(results) >= 1
    assert results[0].chunk_id == "sec_doc"
    assert "rrf_score" not in results[0].metadata




