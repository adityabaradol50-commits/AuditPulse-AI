"""Graph nodes and routing logic for AuditPulse AI LangGraph workflows."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage

from app.agent.state import AgentState
from app.rag.indexer import CodeChunk
from app.rag.retriever import HybridRetriever, RetrievedItem

# GitHub PR URL matching pattern
PR_URL_PATTERN = re.compile(
    r"https?://(?:www\.)?github\.com/[^/\s]+/[^/\s]+/(?:pull|pulls)/\d+",
    re.IGNORECASE,
)

_GLOBAL_RETRIEVER: Optional[HybridRetriever] = None


def get_default_retriever() -> HybridRetriever:
    """Retrieve or lazily initialize the default HybridRetriever."""
    global _GLOBAL_RETRIEVER
    if _GLOBAL_RETRIEVER is None:
        sample_codebase = [
            CodeChunk(
                chunk_id="contracts/VaultDeposit.sol#L1-L35",
                content="""pragma solidity ^0.8.20;

contract VaultDeposit {
    mapping(address => uint256) public balances;
    address public owner;

    function deposit() external payable {
        require(msg.value > 0, "Zero deposit");
        balances[msg.sender] += msg.value;
    }

    // Vulnerability candidate: check-effects-interaction violation
    function withdraw(uint256 amount) external {
        require(balances[msg.sender] >= amount, "Insufficient balance");
        (bool success, ) = msg.sender.call{value: amount}("");
        require(success, "Transfer failed");
        balances[msg.sender] -= amount;
    }
}""",
                file_path="contracts/VaultDeposit.sol",
                start_line=1,
                end_line=35,
                metadata={"category": "smart_contract", "vulnerabilities": ["SWC-107"]},
            ),
            CodeChunk(
                chunk_id="backend/app/main.py#L1-L25",
                content="""from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="AuditPulse AI Backend", version="0.1.0")

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "AuditPulse AI Backend"}""",
                file_path="backend/app/main.py",
                start_line=1,
                end_line=25,
                metadata={"category": "api_backend", "framework": "FastAPI"},
            ),
            CodeChunk(
                chunk_id="frontend/app/page.tsx#L1-L30",
                content="""'use client';
import React, { useState } from 'react';
import dynamic from 'next/dynamic';
const Editor = dynamic(() => import('@monaco-editor/react'), { ssr: false });""",
                file_path="frontend/app/page.tsx",
                start_line=1,
                end_line=30,
                metadata={"category": "frontend", "framework": "Next.js"},
            ),
        ]
        _GLOBAL_RETRIEVER = HybridRetriever(
            chunks=sample_codebase,
            collection_name="auditpulse_agent_kb",
            embedding_dim=32,
        )
        _GLOBAL_RETRIEVER.index(sample_codebase)
    return _GLOBAL_RETRIEVER


def set_default_retriever(retriever: Optional[HybridRetriever]) -> None:
    """Set or override the default HybridRetriever (useful for unit tests)."""
    global _GLOBAL_RETRIEVER
    _GLOBAL_RETRIEVER = retriever


def is_pr_url(text: Optional[str]) -> bool:
    """Check if the given string contains or is a GitHub PR URL."""
    if not text:
        return False
    return bool(PR_URL_PATTERN.search(text) or "github.com" in text and "/pull/" in text)


def extract_pr_url(text: str) -> Optional[str]:
    """Extract a GitHub PR URL from free-form text if present."""
    match = PR_URL_PATTERN.search(text)
    if match:
        return match.group(0)
    if "github.com" in text and "/pull/" in text:
        words = text.split()
        for w in words:
            if "github.com" in w and "/pull/" in w:
                return w.strip("<>()[]\"'")
    return None


def router_node(state: AgentState) -> Dict[str, Any]:
    """Analyze query and context to route between PR static analysis and RAG retrieval."""
    query = state.get("query", "")
    pr_url = state.get("pr_url")

    # If pr_url is not set, attempt to discover it within the query string
    discovered_pr = extract_pr_url(query) if not pr_url else pr_url
    target_pr = pr_url or discovered_pr

    has_pr = is_pr_url(target_pr)
    next_step = "static_analysis" if has_pr else "retriever"

    history = list(state.get("node_history") or [])
    history.append("router_node")

    return {
        "pr_url": target_pr,
        "current_step": next_step,
        "node_history": history,
    }


def route_query(state: AgentState) -> str:
    """Conditional edge function determining the next graph node."""
    step = state.get("current_step", "")
    if step == "static_analysis" or is_pr_url(state.get("pr_url")):
        return "static_analysis"
    return "retriever"


async def retriever_node(state: AgentState) -> Dict[str, Any]:
    """Execute Hybrid RAG retrieval to fetch relevant code and policy context."""
    query = state.get("query", "")
    retriever = get_default_retriever()

    results: List[RetrievedItem] = await retriever.retrieve(query=query, top_n=5)
    serialized_docs = [item.to_dict() for item in results]

    history = list(state.get("node_history") or [])
    history.append("retriever_node")

    return {
        "retrieved_docs": serialized_docs,
        "current_step": "retriever",
        "node_history": history,
    }


def static_analysis_node(state: AgentState) -> Dict[str, Any]:
    """Run mock static analysis simulating Semgrep and Ruff checks on PR diffs."""
    pr_url = state.get("pr_url") or "https://github.com/org/repo/pull/1"

    # Simulated Semgrep and Ruff engine output
    analysis_payload: Dict[str, Any] = {
        "target_pr": pr_url,
        "status": "completed",
        "engines": ["semgrep-v1.80.0", "ruff-v0.6.0", "slither-v0.10.4"],
        "files_analyzed": [
            "contracts/VaultDeposit.sol",
            "backend/app/main.py",
        ],
        "summary": {
            "total_issues": 2,
            "critical": 1,
            "high": 0,
            "medium": 1,
            "low": 0,
            "passed_checks": 18,
        },
        "findings": [
            {
                "rule_id": "auditpulse-reentrancy-eth-transfer",
                "engine": "Semgrep",
                "severity": "CRITICAL",
                "cwe": "CWE-841",
                "swc": "SWC-107",
                "file": "contracts/VaultDeposit.sol",
                "lines": [22, 27],
                "title": "Reentrancy vulnerability via low-level call before state balance update",
                "description": (
                    "State variable 'balances[msg.sender]' is modified after the external "
                    "call 'msg.sender.call{value: amount}(\"\")'."
                ),
                "remediation": "Apply the Checks-Effects-Interactions pattern or inherit OpenZeppelin ReentrancyGuard.",
            },
            {
                "rule_id": "auditpulse-cors-wildcard",
                "engine": "Ruff",
                "severity": "MEDIUM",
                "cwe": "CWE-942",
                "file": "backend/app/main.py",
                "lines": [10, 16],
                "title": "Permissive CORS allow_origins set to wildcard with credentials",
                "description": "allow_origins=['*'] combined with allow_credentials=True creates a potential CSRF/data leakage risk in production.",
                "remediation": "Explicitly restrict origins to trusted domains in production environments.",
            },
        ],
    }

    history = list(state.get("node_history") or [])
    history.append("static_analysis_node")

    return {
        "static_analysis_results": analysis_payload,
        "current_step": "static_analysis",
        "node_history": history,
    }


def synthesis_node(state: AgentState) -> Dict[str, Any]:
    """Synthesize findings from retrieval or static analysis into a final audit report."""
    query = state.get("query", "")
    pr_url = state.get("pr_url")
    retrieved_docs = state.get("retrieved_docs", [])
    static_results = state.get("static_analysis_results", {})

    report_lines: List[str] = []

    if static_results and static_results.get("findings"):
        # PR Static Analysis synthesis
        summary = static_results.get("summary", {})
        findings = static_results.get("findings", [])

        report_lines.append(f"# 🛡️ AuditPulse AI Security Review for Pull Request")
        report_lines.append(f"**Target PR:** `{pr_url}`\n")
        report_lines.append(
            f"**Status:** Completed | **Critical:** {summary.get('critical', 0)} | "
            f"**Medium:** {summary.get('medium', 0)} | **Passed Checks:** {summary.get('passed_checks', 0)}\n"
        )
        report_lines.append("## Identified Findings\n")

        for idx, finding in enumerate(findings, start=1):
            report_lines.append(
                f"### {idx}. [{finding.get('severity')}] {finding.get('title')}"
            )
            report_lines.append(
                f"- **Location:** `{finding.get('file')}` (Lines {finding.get('lines', [0])[0]}-{finding.get('lines', [0])[-1]})"
            )
            report_lines.append(f"- **Engine:** {finding.get('engine')} ({finding.get('rule_id')})")
            report_lines.append(f"- **Detail:** {finding.get('description')}")
            report_lines.append(f"- **Remediation:** {finding.get('remediation')}\n")

    elif retrieved_docs:
        # Codebase Q&A / Knowledge Retrieval synthesis
        report_lines.append(f"# 🔍 AuditPulse AI Code & Policy Context Report")
        report_lines.append(f"**Query:** \"{query}\"\n")
        report_lines.append(f"Found **{len(retrieved_docs)}** relevant context references:\n")

        for idx, doc in enumerate(retrieved_docs, start=1):
            lines_info = doc.get("line_numbers", {})
            start_l = lines_info.get("start", 1)
            end_l = lines_info.get("end", 1)
            score = doc.get("score", 0.0)

            report_lines.append(
                f"### Reference {idx}: `{doc.get('file_path')}` (Lines {start_l}-{end_l}) [RRF: {score:.4f}]"
            )
            code_snippet = doc.get("code_snippet", "").strip()
            # Truncate preview if very long
            snippet_preview = "\n".join(code_snippet.splitlines()[:15])
            report_lines.append(f"```text\n{snippet_preview}\n```\n")

    else:
        # Generic fallback synthesis
        report_lines.append("# AuditPulse AI Audit Response")
        report_lines.append(f"Audit processing complete for query: \"{query}\".")
        report_lines.append("No critical policy violations or matches found in targeted codebase.")

    report_text = "\n".join(report_lines)
    ai_message = AIMessage(content=report_text)

    history = list(state.get("node_history") or [])
    history.append("synthesis_node")

    return {
        "messages": [ai_message],
        "current_step": "synthesis",
        "node_history": history,
    }

