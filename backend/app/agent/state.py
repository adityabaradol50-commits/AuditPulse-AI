"""Agent State definitions and schema for AuditPulse AI LangGraph workflows."""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, NotRequired, Optional, Sequence, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Execution state for the AuditPulse AI auditing graph."""

    messages: Annotated[List[BaseMessage], add_messages]
    query: str
    pr_url: Optional[str]
    retrieved_docs: List[Dict[str, Any]]
    static_analysis_results: Dict[str, Any]
    current_step: str
    node_history: List[str]
    pr_files: NotRequired[List[Dict[str, str]]]
    skipped_files: NotRequired[List[str]]


def create_initial_state(
    query: str,
    pr_url: Optional[str] = None,
    messages: Optional[Sequence[BaseMessage]] = None,
    initial_docs: Optional[List[Dict[str, Any]]] = None,
    pr_files: Optional[List[Dict[str, str]]] = None,
    skipped_files: Optional[List[str]] = None,
) -> AgentState:
    """Helper factory to instantiate an AgentState with defaults."""
    initial_messages: List[BaseMessage] = (
        list(messages) if messages is not None else [HumanMessage(content=query)]
    )

    state: AgentState = {
        "messages": initial_messages,
        "query": query,
        "pr_url": pr_url,
        "retrieved_docs": initial_docs or [],
        "static_analysis_results": {},
        "current_step": "init",
        "node_history": [],
    }
    if pr_files is not None:
        state["pr_files"] = pr_files
    if skipped_files is not None:
        state["skipped_files"] = skipped_files
    return state

