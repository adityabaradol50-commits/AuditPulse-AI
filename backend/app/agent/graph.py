"""Assembles and compiles the AuditPulse AI LangGraph agent workflow."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.nodes import (
    retriever_node,
    route_query,
    router_node,
    static_analysis_node,
    synthesis_node,
)
from app.agent.state import AgentState


def create_agent_graph() -> CompiledStateGraph:
    """Build and compile the multi-node AuditPulse AI agent workflow graph.

    Graph Architecture:
    -------------------
    START
      │
      ▼
    router_node ──(conditional: PR vs Query)──┐
      │                                       │
      ▼ (PR URL)                              ▼ (Code Query)
    static_analysis_node                 retriever_node
      │                                       │
      └──────────────────┬────────────────────┘
                         ▼
                   synthesis_node
                         │
                         ▼
                        END
    """
    workflow = StateGraph(AgentState)

    # Register workflow nodes
    workflow.add_node("router_node", router_node)
    workflow.add_node("retriever_node", retriever_node)
    workflow.add_node("static_analysis_node", static_analysis_node)
    workflow.add_node("synthesis_node", synthesis_node)

    # Entry edge
    workflow.add_edge(START, "router_node")

    # Conditional routing edge from router_node
    workflow.add_conditional_edges(
        "router_node",
        route_query,
        {
            "static_analysis": "static_analysis_node",
            "retriever": "retriever_node",
        },
    )

    # Convergence edges to synthesis
    workflow.add_edge("static_analysis_node", "synthesis_node")
    workflow.add_edge("retriever_node", "synthesis_node")

    # Final termination edge
    workflow.add_edge("synthesis_node", END)

    return workflow.compile()


# Export standard compiled agent application
agent_app: CompiledStateGraph = create_agent_graph()

