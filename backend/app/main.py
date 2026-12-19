from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.agent.graph import agent_app
from app.agent.state import create_initial_state
from app.api.audits import router as audits_router
from app.api.stream import router as stream_router
from app.api.webhooks import router as webhooks_router
from app.db import init_db

app = FastAPI(
    title="AuditPulse AI Backend",
    description="Backend service for AuditPulse AI automated code audit and analysis",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize audit history database
init_db()

# Register SSE streaming router
app.include_router(stream_router)

# Register audit history router
app.include_router(audits_router)

# Register GitHub webhooks router
app.include_router(webhooks_router, prefix="/api/v1/github")


class AuditRequest(BaseModel):
    query: str
    pr_url: Optional[str] = None


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AuditPulse AI Backend",
        "version": "0.1.0",
    }


@app.get("/")
def root():
    return {
        "message": "Welcome to AuditPulse AI API",
        "docs_url": "/docs",
        "health_url": "/health",
        "stream_url": "/api/v1/agent/stream",
        "audits_url": "/api/v1/audits",
        "webhook_url": "/api/v1/github/webhook",
    }


@app.post("/api/audit")
async def run_audit(request: AuditRequest):
    """Trigger multi-agent audit workflow via LangGraph synchronously/batch."""
    initial_state = create_initial_state(query=request.query, pr_url=request.pr_url)
    result = await agent_app.ainvoke(initial_state)
    last_msg = result.get("messages", [])[-1] if result.get("messages") else None
    report_content = getattr(last_msg, "content", "") if last_msg else ""

    return {
        "status": "success",
        "current_step": result.get("current_step"),
        "node_history": result.get("node_history"),
        "pr_url": result.get("pr_url"),
        "retrieved_docs": result.get("retrieved_docs"),
        "static_analysis_results": result.get("static_analysis_results"),
        "report": report_content,
    }
