"""REST endpoints for querying persisted AuditPulse AI audit history."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query

from app.db import get_audit, list_audits

router = APIRouter(prefix="/api/v1/audits", tags=["audits"])


@router.get("")
def list_recent_audits(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    """Return recent completed audits ordered newest first."""
    audits = list_audits(limit=limit, offset=offset)
    return {
        "audits": audits,
        "count": len(audits),
    }


@router.get("/{audit_id}")
def get_audit_detail(audit_id: int) -> Dict[str, Any]:
    """Fetch a single persisted audit report by ID."""
    record = get_audit(audit_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Audit {audit_id} not found")
    return record
