#!/usr/bin/env python3
"""End-to-End Local & Live Webhook Verification Script for AuditPulse AI.

Demonstrates and verifies:
1. Hybrid RAG Engine indexing and reciprocal rank fusion retrieval.
2. Signed GitHub webhook delivery (HMAC-SHA256) for pull_request events.
3. Real-time Server-Sent Events (SSE) streaming of LangGraph agent steps.

Usage:
    # Run in-process test verification (no live server required):
    python backend/scripts/verify_e2e.py

    # Run against a live local or remote server:
    python backend/scripts/verify_e2e.py --url http://localhost:8000
    python backend/scripts/verify_e2e.py --url https://auditpulse-backend.onrender.com
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import os
import sys
import time
from typing import Any, Dict, List

# Ensure backend root is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(SCRIPT_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import httpx

from app.api.stream import generate_agent_stream
from app.api.webhooks import set_github_client
from app.integrations.github import GitHubClient
from app.main import app
from app.rag.indexer import CodeChunk
from app.rag.retriever import HybridRetriever


# ANSI terminal styling
BOLD = "\033[1m"
GREEN = "\033[32m"
BLUE = "\033[34m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
RED = "\033[31m"
RESET = "\033[0m"


def print_header(title: str) -> None:
    print(f"\n{BOLD}{CYAN}{'=' * 70}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{'=' * 70}{RESET}")


def print_step(step_num: int, title: str) -> None:
    print(f"\n{BOLD}{BLUE}▶ Step {step_num}: {title}{RESET}")


# ------------------------------------------------------------------------------
# 1. Hybrid RAG Engine Verification
# ------------------------------------------------------------------------------

async def verify_rag_engine() -> bool:
    """Index sample code and perform Reciprocal Rank Fusion retrieval."""
    print_step(1, "Indexing Sample Vulnerabilities into Hybrid RAG Engine")

    sample_chunks = [
        CodeChunk(
            chunk_id="contracts/VaultDeposit.sol#L1-L25",
            content="""pragma solidity ^0.8.20;
contract VaultDeposit {
    mapping(address => uint256) public balances;
    function withdraw(uint256 amount) external {
        require(balances[msg.sender] >= amount, "Insufficient balance");
        (bool success, ) = msg.sender.call{value: amount}("");
        require(success, "Transfer failed");
        balances[msg.sender] -= amount;
    }
}""",
            file_path="contracts/VaultDeposit.sol",
            start_line=1,
            end_line=25,
            metadata={"category": "smart_contract", "cwe": "CWE-841", "swc": "SWC-107"},
        ),
        CodeChunk(
            chunk_id="backend/app/main.py#L1-L20",
            content="""from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)""",
            file_path="backend/app/main.py",
            start_line=1,
            end_line=20,
            metadata={"category": "api_security", "cwe": "CWE-942"},
        ),
    ]

    print(f"  • Building in-memory HybridRetriever with dense embeddings + BM25...")
    retriever = HybridRetriever(
        chunks=sample_chunks,
        collection_name="auditpulse_e2e_kb",
        embedding_dim=32,
    )
    retriever.index(sample_chunks)
    print(f"  {GREEN}✓{RESET} Successfully indexed {len(sample_chunks)} code chunks.")

    query = "Explain reentrancy vulnerability in withdraw method and state ordering"
    print(f"  • Query: \"{query}\"")
    results = await retriever.retrieve(query=query, top_n=2)

    assert len(results) > 0, "RAG retrieval returned no documents"
    top_doc = results[0]
    print(f"  {GREEN}✓{RESET} Top Retrieval Match:")
    print(f"    - File: {BOLD}{top_doc.file_path}{RESET}")
    print(f"    - RRF Score: {YELLOW}{top_doc.score:.4f}{RESET}")
    print(f"    - Chunk ID: {top_doc.chunk_id}")
    return True


# ------------------------------------------------------------------------------
# 2. Signed GitHub Webhook Delivery Simulation
# ------------------------------------------------------------------------------

def sign_payload(secret: str, body_bytes: bytes) -> str:
    """Generate X-Hub-Signature-256 header."""
    digest = hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


async def verify_github_webhook(base_url: str | None = None) -> bool:
    """Send a signed pull_request.opened webhook payload."""
    print_step(2, "Simulating Signed GitHub Webhook Delivery (HMAC-SHA256)")

    secret =os.getenv("GITHUB_WEBHOOK_SECRET", "auditpulse_e2e_secret_9988")
    mock_payload = {
        "action": "opened",
        "pull_request": {
            "number": 42,
            "title": "fix(vault): update withdrawal logic and state mutation",
            "html_url": "https://github.com/AuditPulse-AI/contracts/pull/42",
            "diff_url": "https://github.com/AuditPulse-AI/contracts/pull/42.diff",
            "head": {"sha": "c0ffee1234567890abcdef1234567890abcdef12"},
        },
        "repository": {
            "name": "contracts",
            "owner": {"login": "AuditPulse-AI"},
        },
    }

    body_bytes = json.dumps(mock_payload).encode("utf-8")
    signature = sign_payload(secret, body_bytes)

    headers = {
        "Content-Type": "application/json",
        "X-GitHub-Event": "pull_request",
        "X-Hub-Signature-256": signature,
    }

    if base_url:
        target_url = f"{base_url.rstrip('/')}/api/v1/github/webhook"
        print(f"  • Sending HTTP POST to live endpoint: {target_url}")
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(target_url, content=body_bytes, headers=headers)
            status_code = resp.status_code
            resp_data = resp.json()
    else:
        print(f"  • Invoking in-process FastAPI webhook router with HMAC secret...")
        set_github_client(GitHubClient(webhook_secret=secret, api_token="fake_token"))
        from fastapi.testclient import TestClient
        client = TestClient(app)
        resp = client.post("/api/v1/github/webhook", content=body_bytes, headers=headers)
        status_code = resp.status_code
        resp_data = resp.json()

    print(f"  • HTTP Status: {BOLD}{status_code}{RESET}")
    print(f"  • Response Body: {json.dumps(resp_data, indent=2)}")

    assert status_code == 200, f"Expected 200, got {status_code}"
    assert resp_data.get("status") == "accepted", f"Webhook not accepted: {resp_data}"
    print(f"  {GREEN}✓{RESET} Webhook successfully validated and accepted by AuditPulse AI.")
    return True


# ------------------------------------------------------------------------------
# 3. Server-Sent Events (SSE) Live Stream Verification
# ------------------------------------------------------------------------------

async def verify_sse_stream(base_url: str | None = None) -> bool:
    """Connect to /api/v1/agent/stream and stream LangGraph state transitions."""
    print_step(3, "Connecting to Real-Time SSE Agent Execution Stream")

    query = "Analyze https://github.com/AuditPulse-AI/contracts/pull/42 for security flaws"
    print(f"  • Target Query: \"{query}\"")
    print(f"  • Streaming execution trail:")

    event_count = 0
    final_report = ""

    if base_url:
        target_url = f"{base_url.rstrip('/')}/api/v1/agent/stream"
        print(f"  • Connecting to live SSE endpoint: {target_url}")
        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream(
                "POST", target_url, json={"query": query}
            ) as response:
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str.strip() == "[DONE]":
                            print(f"\n  {GREEN}✓{RESET} Received stream terminal marker: {BOLD}[DONE]{RESET}")
                            break
                        try:
                            event = json.loads(data_str)
                            event_count += 1
                            node = event.get("node")
                            step = event.get("step")
                            print(f"    ├─ [{event_count}] Node: {YELLOW}{node:<22}{RESET} | Step: {CYAN}{step:<16}{RESET}")
                            if event.get("report"):
                                final_report = event["report"]
                        except json.JSONDecodeError:
                            pass
    else:
        # In-process asynchronous stream consumption
        print(f"  • Consuming in-process generator: generate_agent_stream()")
        async for sse_chunk in generate_agent_stream(query=query):
            for line in sse_chunk.splitlines():
                if not line.strip():
                    continue
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        print(f"\n  {GREEN}✓{RESET} Received stream terminal marker: {BOLD}[DONE]{RESET}")
                        break
                    try:
                        event = json.loads(data_str)
                        event_count += 1
                        node = event.get("node")
                        step = event.get("step")
                        print(f"    ├─ [{event_count}] Node: {YELLOW}{node:<22}{RESET} | Step: {CYAN}{step:<16}{RESET}")
                        if event.get("report"):
                            final_report = event["report"]
                    except json.JSONDecodeError:
                        pass

    assert event_count >= 2, f"Expected multiple node events, got {event_count}"
    print(f"\n  {GREEN}✓{RESET} Successfully captured {event_count} state machine transitions.")

    if final_report:
        print(f"\n{BOLD}Generated Executive Summary Preview:{RESET}")
        preview_lines = final_report.strip().splitlines()[:12]
        for l in preview_lines:
            print(f"    {l}")
        if len(final_report.strip().splitlines()) > 12:
            print(f"    ... [truncated for display]")

    return True


# ------------------------------------------------------------------------------
# Main Runner
# ------------------------------------------------------------------------------

async def main_async(base_url: str | None = None) -> int:
    print_header(f"AuditPulse AI — End-to-End System Verification")
    mode_desc = f"Live Server ({base_url})" if base_url else "Standalone In-Process"
    print(f"  Target Execution Mode: {BOLD}{mode_desc}{RESET}")
    start_time = time.time()

    try:
        # 1. Test RAG
        await verify_rag_engine()

        # 2. Test GitHub Webhook
        await verify_github_webhook(base_url)

        # 3. Test SSE Stream
        await verify_sse_stream(base_url)

        elapsed = time.time() - start_time
        print_header(f"All Verification Checks Passed in {elapsed:.2f}s! 🎉")
        return 0

    except Exception as exc:
        print(f"\n{RED}{BOLD}❌ Verification failed:{RESET} {exc}")
        import traceback
        traceback.print_exc()
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="AuditPulse AI E2E Verification Script")
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Optional base URL of running backend (e.g. http://localhost:8000 or Render URL)",
    )
    args = parser.parse_args()
    exit_code = asyncio.run(main_async(args.url))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

