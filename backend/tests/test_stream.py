"""Tests for AuditPulse AI Server-Sent Events (SSE) streaming endpoint."""

import json
import httpx
import pytest
from app.main import app


@pytest.mark.anyio
async def test_sse_stream_pr_audit_path():
    """Verify that /api/v1/agent/stream yields formatted SSE events for PR reviews and ends with [DONE]."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        async with client.stream(
            "POST",
            "/api/v1/agent/stream",
            json={"query": "Perform audit on https://github.com/AuditPulse-AI/contracts/pull/42"},
        ) as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers["content-type"]

            data_events = []
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    payload = line[6:].strip()
                    data_events.append(payload)

            # Ensure we received multiple events and the final terminal marker
            assert len(data_events) >= 3
            assert data_events[-1] == "[DONE]"

            # Parse JSON events prior to [DONE]
            json_events = [json.loads(ev) for ev in data_events[:-1]]

            # Verify nodes executed in sequence
            node_names = [ev["node"] for ev in json_events]
            assert "router_node" in node_names
            assert "static_analysis_node" in node_names
            assert "synthesis_node" in node_names

            # Verify static analysis findings present
            static_node_ev = next(ev for ev in json_events if ev["node"] == "static_analysis_node")
            assert "static_analysis_results" in static_node_ev
            assert static_node_ev["static_analysis_results"]["status"] == "completed"

            # Verify synthesis completion
            synthesis_ev = json_events[-1]
            assert synthesis_ev["is_complete"] is True
            assert len(synthesis_ev["report"]) > 0
            assert "Security Review" in synthesis_ev["report"]


@pytest.mark.anyio
async def test_sse_stream_code_query_path():
    """Verify that /api/v1/agent/stream correctly routes code queries to retriever and streams citations."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        async with client.stream(
            "POST",
            "/api/v1/agent/stream",
            json={"query": "How is reentrancy prevented in the vault contract?"},
        ) as response:
            assert response.status_code == 200

            data_events = []
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data_events.append(line[6:].strip())

            assert data_events[-1] == "[DONE]"
            json_events = [json.loads(ev) for ev in data_events[:-1]]

            node_names = [ev["node"] for ev in json_events]
            assert "router_node" in node_names
            assert "retriever_node" in node_names
            assert "synthesis_node" in node_names

            # Check that retrieved docs were sent
            retriever_ev = next(ev for ev in json_events if ev["node"] == "retriever_node")
            assert len(retriever_ev["retrieved_docs"]) >= 1

            synthesis_ev = json_events[-1]
            assert synthesis_ev["is_complete"] is True
            assert "AuditPulse AI Code & Policy Context Report" in synthesis_ev["report"]


@pytest.mark.anyio
async def test_sse_stream_input_guardrails():
    """Verify input validation and payload/query size guardrails on /api/v1/agent/stream."""
    from app.api.stream import MAX_BODY_BYTES, MAX_PR_URL_CHARS, MAX_QUERY_CHARS

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        # 1. Empty / whitespace query -> 400
        resp_empty = await client.post("/api/v1/agent/stream", json={"query": "   "})
        assert resp_empty.status_code == 400

        # 2. Oversized query -> 413
        resp_long_query = await client.post(
            "/api/v1/agent/stream", json={"query": "A" * (MAX_QUERY_CHARS + 1)}
        )
        assert resp_long_query.status_code == 413

        # 3. Oversized raw body -> 413
        oversized_raw = json.dumps({"query": "x", "extra": "B" * (MAX_BODY_BYTES + 100)})
        resp_big_body = await client.post(
            "/api/v1/agent/stream",
            content=oversized_raw,
            headers={"Content-Type": "application/json"},
        )
        assert resp_big_body.status_code == 413

        # 4. Invalid pr_url scheme -> 400
        resp_bad_pr = await client.post(
            "/api/v1/agent/stream",
            json={"query": "Audit PR", "pr_url": "ftp://github.com/org/repo/pull/1"},
        )
        assert resp_bad_pr.status_code == 400

        # 5. Oversized pr_url -> 413
        resp_long_pr = await client.post(
            "/api/v1/agent/stream",
            json={"query": "Audit PR", "pr_url": "https://github.com/" + "a" * MAX_PR_URL_CHARS},
        )
        assert resp_long_pr.status_code == 413


@pytest.mark.anyio
async def test_sse_stream_rate_limiting(monkeypatch):
    """Verify POST /api/v1/agent/stream returns 429 Too Many Requests when limit is exceeded."""
    from app.api.rate_limit import reset_rate_limiter

    reset_rate_limiter()
    monkeypatch.setenv("RATE_LIMIT_STREAM_PER_MIN", "2")

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            for _ in range(2):
                resp = await client.post(
                    "/api/v1/agent/stream",
                    json={"query": "Explain reentrancy"},
                )
                assert resp.status_code == 200

            resp_limited = await client.post(
                "/api/v1/agent/stream",
                json={"query": "Explain reentrancy"},
            )
            assert resp_limited.status_code == 429
            assert "Retry-After" in resp_limited.headers
    finally:
        reset_rate_limiter()



