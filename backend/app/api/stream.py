"""Server-Sent Events (SSE) streaming endpoint for AuditPulse AI LangGraph agent."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.agent.graph import agent_app
from app.agent.state import create_initial_state

router = APIRouter(prefix="/api/v1/agent", tags=["agent-stream"])


class StreamAuditRequest(BaseModel):
    """Payload for triggering a real-time agent audit stream."""

    query: str
    pr_url: Optional[str] = None


async def generate_agent_stream(
    query: str, pr_url: Optional[str] = None
) -> AsyncGenerator[str, None]:
    """Iterate through LangGraph execution steps and yield formatted SSE events."""
    initial_state = create_initial_state(query=query, pr_url=pr_url)

    accumulated: Dict[str, Any] = {
        "node_history": [],
        "retrieved_docs": [],
        "static_analysis_results": {},
        "current_step": "init",
        "pr_url": pr_url,
        "query": query,
        "report": "",
    }

    try:
        async for chunk in agent_app.astream(initial_state):
            for node_name, node_output in chunk.items():
                if not isinstance(node_output, dict):
                    continue

                # Merge state updates into accumulated tracking
                if "node_history" in node_output:
                    accumulated["node_history"] = node_output["node_history"]
                elif node_name not in accumulated["node_history"]:
                    accumulated["node_history"].append(node_name)

                if "current_step" in node_output:
                    accumulated["current_step"] = node_output["current_step"]

                if "pr_url" in node_output and node_output["pr_url"]:
                    accumulated["pr_url"] = node_output["pr_url"]

                if "retrieved_docs" in node_output:
                    accumulated["retrieved_docs"] = node_output["retrieved_docs"]

                if "static_analysis_results" in node_output:
                    accumulated["static_analysis_results"] = node_output[
                        "static_analysis_results"
                    ]

                # Extract report content if synthesis node finished
                if "messages" in node_output and node_output["messages"]:
                    last_msg = node_output["messages"][-1]
                    accumulated["report"] = getattr(last_msg, "content", str(last_msg))

                is_complete = node_name == "synthesis_node"

                # Construct SSE event payload
                event_data = {
                    "node": node_name,
                    "step": accumulated["current_step"],
                    "node_history": list(accumulated["node_history"]),
                    "pr_url": accumulated.get("pr_url"),
                    "retrieved_docs": accumulated.get("retrieved_docs", []),
                    "static_analysis_results": accumulated.get(
                        "static_analysis_results", {}
                    ),
                    "report": accumulated.get("report", ""),
                    "is_complete": is_complete,
                }

                yield f"data: {json.dumps(event_data)}\n\n"
                await asyncio.sleep(0.03)

    except Exception as exc:
        error_payload = {
            "node": "error",
            "step": "failed",
            "error": str(exc),
            "is_complete": True,
        }
        yield f"data: {json.dumps(error_payload)}\n\n"

    # Terminal stream completion marker
    yield "data: [DONE]\n\n"


@router.post("/stream")
async def stream_agent_execution(request: StreamAuditRequest) -> StreamingResponse:
    """Stream real-time LangGraph node execution steps and audit synthesis report.

    Yields Server-Sent Events (SSE) as each node executes, culminating in `data: [DONE]`.
    """
    return StreamingResponse(
        generate_agent_stream(query=request.query, pr_url=request.pr_url),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "Access-Control-Allow-Origin": "*",
        },
    )

