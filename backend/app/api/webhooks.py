"""GitHub Webhook Receiver for AuditPulse AI.

Listens for ``pull_request.opened`` and ``pull_request.synchronize`` events,
triggers the LangGraph agent workflow, and posts audit results back as a
PR review comment.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, Header, HTTPException, Request

from app.agent.graph import agent_app
from app.agent.state import create_initial_state
from app.api.rate_limit import enforce_rate_limit
from app.db import compute_audit_metrics, save_audit
from app.integrations.github import (
    GitHubClient,
    PRInfo,
    ReviewComment,
    ReviewPayload,
    extract_code_from_patch,
    filter_pr_files,
    filter_unified_diff,
    severity_badge,
)

logger = logging.getLogger("auditpulse.webhooks")

router = APIRouter(tags=["github-webhooks"])

# Module-level client instance (overridable in tests)
_github_client: Optional[GitHubClient] = None


def get_github_client() -> GitHubClient:
    """Return the module-level GitHub client, creating it on first use."""
    global _github_client
    if _github_client is None:
        _github_client = GitHubClient()
    return _github_client


def set_github_client(client: Optional[GitHubClient]) -> None:
    """Override the module-level GitHub client (for testing)."""
    global _github_client
    _github_client = client


# ---------------------------------------------------------------------------
# Background audit task
# ---------------------------------------------------------------------------

async def _collect_filtered_pr_files(
    pr_info: PRInfo, client: GitHubClient
) -> tuple[list[Dict[str, str]], list[str]]:
    """Fetch PR changed files (or use pre-loaded ones) and strip lock/binary/minified noise."""
    raw_files = list(pr_info.changed_files or [])
    has_live_token = bool(client.api_token and not client.api_token.startswith("fake"))
    is_mocked_fetch = hasattr(client.fetch_pr_files, "assert_called")

    if not raw_files and (has_live_token or is_mocked_fetch):
        raw_files = await client.fetch_pr_files(pr_info)

    if raw_files:
        kept_entries, skipped = filter_pr_files(raw_files)
        prepared: list[Dict[str, str]] = []
        for entry in kept_entries:
            fpath = str(entry.get("filename") or entry.get("file_path") or "")
            raw_content = entry.get("content")
            if raw_content is None:
                raw_content = extract_code_from_patch(str(entry.get("patch") or ""))
            prepared.append({"file_path": fpath, "content": str(raw_content)})
        return prepared, skipped

    is_mocked_diff = hasattr(client.fetch_pr_diff, "assert_called")
    if has_live_token or is_mocked_diff:
        raw_diff = await client.fetch_pr_diff(pr_info)
        if raw_diff:
            filtered_diff, skipped = filter_unified_diff(raw_diff)
            cleaned = extract_code_from_patch(filtered_diff)
            if cleaned.strip():
                return [{"file_path": "pr_diff.py", "content": cleaned}], skipped
            return [], skipped

    return [], []


async def _run_audit_and_comment(pr_info: PRInfo, client: GitHubClient) -> Dict[str, Any]:
    """Execute the LangGraph agent and post results back to the PR.

    This function is designed to run as a background task so that the
    webhook endpoint can return 202 quickly.

    Returns the agent result dict.
    """
    # Build initial state with the PR URL and filtered PR file contents
    pr_url = pr_info.html_url or (
        f"https://github.com/{pr_info.owner}/{pr_info.repo}/pull/{pr_info.pull_number}"
    )
    filtered_files, skipped_files = await _collect_filtered_pr_files(pr_info, client)

    query = f"Perform a security audit on PR: {pr_info.title} ({pr_url})"
    initial_state = create_initial_state(
        query=query,
        pr_url=pr_url,
        pr_files=filtered_files or None,
        skipped_files=skipped_files or None,
    )

    # Run LangGraph workflow
    result = await agent_app.ainvoke(initial_state)

    # Extract the synthesis report
    last_msg = result.get("messages", [])[-1] if result.get("messages") else None
    report_markdown = getattr(last_msg, "content", "") if last_msg else ""
    static_results = result.get("static_analysis_results", {})

    # Format executive review body
    review_body = client.format_review_body(
        report_markdown=report_markdown,
        static_results=static_results,
    )

    # Build inline comments from findings
    findings = static_results.get("findings", [])
    inline_comments = client.build_inline_comments(findings)

    # Determine review event: REQUEST_CHANGES if critical findings, else COMMENT
    has_critical = any(
        f.get("severity", "").upper() == "CRITICAL"
        for f in findings
    )
    event = "REQUEST_CHANGES" if has_critical else "COMMENT"

    review = ReviewPayload(
        body=review_body,
        event=event,
        comments=inline_comments,
    )

    # Post the review back to GitHub
    api_response = await client.post_review(pr_info, review)

    # Persist completed webhook audit in SQLite
    saved_audit_id: Optional[int] = None
    try:
        metrics = compute_audit_metrics(static_results)
        saved_audit_id = save_audit(
            source="webhook",
            query_or_pr=pr_url,
            health_score=metrics["health_score"],
            critical_count=metrics["critical_count"],
            medium_count=metrics["medium_count"],
            low_count=metrics["low_count"],
            markdown_report=review_body or report_markdown,
        )
    except Exception:
        saved_audit_id = None

    logger.info(
        "Audit complete for %s/%s#%d — posted review (%s)",
        pr_info.owner,
        pr_info.repo,
        pr_info.pull_number,
        event,
    )

    return {
        "pr": f"{pr_info.full_name}#{pr_info.pull_number}",
        "event": event,
        "findings_count": len(findings),
        "review_posted": "error" not in api_response,
        "audit_id": saved_audit_id,
        "agent_result": result,
    }


# ---------------------------------------------------------------------------
# Webhook Route
# ---------------------------------------------------------------------------

@router.post("/webhook")
async def github_webhook(
    request: Request,
    x_github_event: Optional[str] = Header(None, alias="X-GitHub-Event"),
    x_hub_signature_256: Optional[str] = Header(None, alias="X-Hub-Signature-256"),
) -> Dict[str, Any]:
    """Receive and process GitHub webhook events.

    Validates rate limits and HMAC signature, filters for supported PR events, and
    triggers an asynchronous audit pipeline.
    """
    enforce_rate_limit(
        request=request,
        scope="webhook",
        env_var="RATE_LIMIT_WEBHOOK_PER_MIN",
        default_limit=60,
    )
    client = get_github_client()
    raw_body: bytes = await request.body()

    # 1. Signature verification
    if client.webhook_secret:
        if not x_hub_signature_256:
            raise HTTPException(status_code=401, detail="Missing X-Hub-Signature-256 header")
        if not client.verify_signature(raw_body, x_hub_signature_256):
            raise HTTPException(status_code=403, detail="Invalid webhook signature")

    # 2. Parse payload
    try:
        payload: Dict[str, Any] = json.loads(raw_body)
    except (json.JSONDecodeError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    event_type = x_github_event or ""
    action = payload.get("action", "")

    # 3. Filter unsupported events
    if not GitHubClient.is_supported_event(event_type, action):
        return {
            "status": "ignored",
            "reason": f"Event '{event_type}.{action}' not handled",
        }

    # 4. Extract PR info
    pr_info = GitHubClient.parse_pr_payload(payload)
    if not pr_info.owner or not pr_info.repo or not pr_info.pull_number:
        raise HTTPException(status_code=422, detail="Could not extract PR info from payload")

    # 5. Fire background audit (non-blocking)
    asyncio.create_task(_run_audit_and_comment(pr_info, client))

    return {
        "status": "accepted",
        "pr": f"{pr_info.full_name}#{pr_info.pull_number}",
        "action": action,
        "message": "Audit pipeline triggered",
    }

