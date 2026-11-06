"""Unit and integration tests for the AuditPulse AI LangGraph Agent Core."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent.graph import agent_app, create_agent_graph
from app.agent.nodes import (
    extract_pr_url,
    is_pr_url,
    retriever_node,
    route_query,
    router_node,
    static_analysis_node,
    synthesis_node,
)
from app.agent.state import AgentState, create_initial_state


# ============================================================================
# 1. Router Node and Detection Tests
# ============================================================================


def test_is_pr_url_and_extractor():
    """Test recognition and extraction of GitHub PR URLs."""
    valid_url = "https://github.com/AuditPulse-AI/auditpulse-core/pull/42"
    assert is_pr_url(valid_url) is True
    assert extract_pr_url(valid_url) == valid_url

    embedded_text = "Please audit this incoming patch: https://github.com/org/repo/pull/123 now."
    assert is_pr_url(embedded_text) is True
    assert extract_pr_url(embedded_text) == "https://github.com/org/repo/pull/123"

    plain_query = "How is reentrancy guarded in the vault contract?"
    assert is_pr_url(plain_query) is False
    assert extract_pr_url(plain_query) is None


def test_router_node_with_explicit_pr_url():
    """Verify router_node routes to static_analysis when pr_url is provided."""
    state = create_initial_state(
        query="Check this PR",
        pr_url="https://github.com/AuditPulse-AI/auditpulse-core/pull/99",
    )
    result = router_node(state)

    assert result["current_step"] == "static_analysis"
    assert result["pr_url"] == "https://github.com/AuditPulse-AI/auditpulse-core/pull/99"
    assert result["node_history"] == ["router_node"]

    # Verify conditional edge decision
    assert route_query({**state, **result}) == "static_analysis"


def test_router_node_with_query_embedded_pr_url():
    """Verify router_node discovers PR URL inside free-form query string."""
    state = create_initial_state(
        query="Audit the changes in https://github.com/uniswap/v4-core/pull/105 before merge"
    )
    result = router_node(state)

    assert result["current_step"] == "static_analysis"
    assert result["pr_url"] == "https://github.com/uniswap/v4-core/pull/105"
    assert result["node_history"] == ["router_node"]
    assert route_query({**state, **result}) == "static_analysis"


def test_router_node_with_standard_query():
    """Verify router_node routes standard code questions to the retriever."""
    state = create_initial_state(
        query="Explain how the withdraw function calculates balances"
    )
    result = router_node(state)

    assert result["current_step"] == "retriever"
    assert result["pr_url"] is None
    assert result["node_history"] == ["router_node"]
    assert route_query({**state, **result}) == "retriever"


# ============================================================================
# 2. Individual Node Execution Tests
# ============================================================================


@pytest.mark.anyio
async def test_retriever_node_execution():
    """Test that retriever_node executes HybridRetriever and populates retrieved_docs."""
    state = create_initial_state(query="withdraw balances call")
    result = await retriever_node(state)

    assert result["current_step"] == "retriever"
    assert "retriever_node" in result["node_history"]

    docs = result["retrieved_docs"]
    assert isinstance(docs, list)
    assert len(docs) >= 1

    first_doc = docs[0]
    assert "file_path" in first_doc
    assert "code_snippet" in first_doc
    assert "line_numbers" in first_doc
    assert "score" in first_doc


def test_static_analysis_node_execution():
    """Test that static_analysis_node generates structured finding payloads."""
    pr_target = "https://github.com/AuditPulse-AI/auditpulse-core/pull/15"
    state = create_initial_state(query="Analyze PR", pr_url=pr_target)

    result = static_analysis_node(state)

    assert result["current_step"] == "static_analysis"
    assert "static_analysis_node" in result["node_history"]

    res = result["static_analysis_results"]
    assert res["status"] == "completed"
    assert res["target_pr"] == pr_target
    assert "findings" in res
    assert len(res["findings"]) >= 1

    finding = res["findings"][0]
    assert "severity" in finding
    assert "rule_id" in finding
    assert "file" in finding
    assert "lines" in finding
    assert "remediation" in finding


def test_synthesis_node_with_findings():
    """Test synthesis_node generates an AIMessage report from static analysis results."""
    mock_static_results = {
        "status": "completed",
        "summary": {"critical": 1, "medium": 0, "passed_checks": 12},
        "findings": [
            {
                "severity": "CRITICAL",
                "title": "Reentrancy detected",
                "file": "contracts/Vault.sol",
                "lines": [22, 28],
                "engine": "Semgrep",
                "rule_id": "SWC-107",
                "description": "State updated after transfer",
                "remediation": "Use nonReentrant modifier",
            }
        ],
    }

    state: AgentState = {
        "messages": [HumanMessage(content="Audit PR")],
        "query": "Audit PR",
        "pr_url": "https://github.com/org/repo/pull/7",
        "retrieved_docs": [],
        "static_analysis_results": mock_static_results,
        "current_step": "static_analysis",
        "node_history": ["router_node", "static_analysis_node"],
    }

    result = synthesis_node(state)

    assert result["current_step"] == "synthesis"
    assert result["node_history"] == ["router_node", "static_analysis_node", "synthesis_node"]
    assert len(result["messages"]) == 1

    msg = result["messages"][0]
    assert isinstance(msg, AIMessage)
    assert "Reentrancy detected" in msg.content
    assert "contracts/Vault.sol" in msg.content
    assert "https://github.com/org/repo/pull/7" in msg.content


# ============================================================================
# 3. End-to-End LangGraph agent_app Execution Tests
# ============================================================================


@pytest.mark.anyio
async def test_agent_app_ainvoke_pr_path():
    """End-to-end test of the PR static analysis workflow path through the compiled graph."""
    inputs = create_initial_state(
        query="Perform complete audit on https://github.com/AuditPulse-AI/contracts/pull/88"
    )

    final_state = await agent_app.ainvoke(inputs)

    # 1. Node traversal sequence must be router_node -> static_analysis_node -> synthesis_node
    assert final_state["node_history"] == [
        "router_node",
        "static_analysis_node",
        "synthesis_node",
    ]

    # 2. State attributes populated correctly
    assert final_state["current_step"] == "synthesis"
    assert final_state["pr_url"] == "https://github.com/AuditPulse-AI/contracts/pull/88"
    assert "findings" in final_state["static_analysis_results"]
    assert len(final_state["static_analysis_results"]["findings"]) >= 1

    # 3. Output message is an AIMessage containing PR review
    last_message = final_state["messages"][-1]
    assert isinstance(last_message, AIMessage)
    assert "AuditPulse AI Security Review for Pull Request" in last_message.content
    assert "CRITICAL" in last_message.content


@pytest.mark.anyio
async def test_agent_app_ainvoke_retriever_path():
    """End-to-end test of the knowledge retrieval workflow path through the compiled graph."""
    inputs = create_initial_state(
        query="What endpoints exist in the FastAPI backend?"
    )

    final_state = await agent_app.ainvoke(inputs)

    # 1. Node traversal sequence must be router_node -> retriever_node -> synthesis_node
    assert final_state["node_history"] == [
        "router_node",
        "retriever_node",
        "synthesis_node",
    ]

    # 2. State attributes populated correctly
    assert final_state["current_step"] == "synthesis"
    assert final_state["pr_url"] is None
    assert len(final_state["retrieved_docs"]) >= 1

    # 3. Output message is an AIMessage containing context citations
    last_message = final_state["messages"][-1]
    assert isinstance(last_message, AIMessage)
    assert "AuditPulse AI Code & Policy Context Report" in last_message.content


def test_agent_app_sync_invoke():
    """Ensure synchronous agent_app.invoke() runs cleanly across the compiled graph."""
    app = create_agent_graph()
    inputs = create_initial_state(
        query="Check PR https://github.com/AuditPulse-AI/auditpulse-core/pull/5"
    )

    final_state = app.invoke(inputs)
    assert final_state["node_history"] == [
        "router_node",
        "static_analysis_node",
        "synthesis_node",
    ]
    assert len(final_state["messages"]) >= 2
    assert isinstance(final_state["messages"][-1], AIMessage)

