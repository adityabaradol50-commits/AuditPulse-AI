"""Server-Sent Events (SSE) streaming endpoint for AuditPulse AI LangGraph agent."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ValidationError

from app.agent.graph import agent_app
from app.agent.state import create_initial_state
from app.api.rate_limit import enforce_rate_limit
from app.db import compute_audit_metrics, save_audit

router = APIRouter(prefix="/api/v1/agent", tags=["agent-stream"])

# Input guardrails for stream requests
MAX_BODY_BYTES = 16_384
MAX_QUERY_CHARS = 10_000
MAX_PR_URL_CHARS = 512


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

                saved_audit_id: Optional[int] = None
                if is_complete:
                    try:
                        metrics = compute_audit_metrics(
                            accumulated.get("static_analysis_results")
                        )
                        saved_audit_id = save_audit(
                            source="ui",
                            query_or_pr=accumulated.get("pr_url") or query,
                            health_score=metrics["health_score"],
                            critical_count=metrics["critical_count"],
                            medium_count=metrics["medium_count"],
                            low_count=metrics["low_count"],
                            markdown_report=accumulated.get("report", ""),
                        )
                    except Exception:
                        saved_audit_id = None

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
                    "audit_id": saved_audit_id,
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
async def stream_agent_execution(raw_request: Request) -> StreamingResponse:
    """Stream real-time LangGraph node execution steps and audit synthesis report.

    Enforces rate limits and payload/query size guardrails and yields Server-Sent
    Events (SSE) as each node executes, culminating in `data: [DONE]`.
    """
    enforce_rate_limit(
        request=raw_request,
        scope="stream",
        env_var="RATE_LIMIT_STREAM_PER_MIN",
        default_limit=30,
    )
    raw_body = await raw_request.body()
    if len(raw_body) > MAX_BODY_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Request payload too large ({len(raw_body)} bytes > {MAX_BODY_BYTES} limit).",
        )

    try:
        payload_dict = json.loads(raw_body)
        request = StreamAuditRequest.model_validate(payload_dict)
    except (json.JSONDecodeError, ValueError, ValidationError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid stream request payload: {exc}")

    if not request.query or not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    if len(request.query) > MAX_QUERY_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Query exceeds maximum length of {MAX_QUERY_CHARS} characters.",
        )

    if request.pr_url is not None:
        pr_clean = request.pr_url.strip()
        if len(pr_clean) > MAX_PR_URL_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"pr_url exceeds maximum length of {MAX_PR_URL_CHARS} characters.",
            )
        if pr_clean and not pr_clean.startswith(("http://", "https://")):
            raise HTTPException(
                status_code=400,
                detail="pr_url must be a valid HTTP or HTTPS URL.",
            )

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

